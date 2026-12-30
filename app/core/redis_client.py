# app/core/redis_client.py

import asyncio
from redis import asyncio as aioredis
from redis.exceptions import RedisError
from typing import Optional
import json
import logging
import time
from app.core.metrics import metrics # 260325 추가

logger = logging.getLogger(__name__)


class RedisUnavailableError(Exception):
    """Redis 조회가 불가능해 블랙리스트 여부를 확인할 수 없을 때 던짐 (fail-closed 처리용)"""
    pass


class RedisClient:
    """
    Redis 클라이언트 (싱글톤)
    
    추천 결과 캐싱 및 JWT 블랙리스트 관리
    """
    
    def __init__(self):
        self.redis: Optional[aioredis.Redis] = None
        
    async def connect(self, redis_url: str = "redis://localhost:6379/0") -> bool:
        # Keep the pool even if startup probes fail. redis-py reconnects on
        # subsequent commands, including readiness probes.
        self.redis = aioredis.from_url(
            redis_url, encoding="utf-8", decode_responses=True,
            socket_connect_timeout=2, socket_timeout=2,
        )
        for attempt in range(5):
            if await self.is_connected():
                return True
            if attempt < 4:
                await asyncio.sleep(min(0.25 * 2**attempt, 1.0))
        return False

    async def is_connected(self) -> bool:
        if self.redis is None:
            return False
        try:
            return bool(await self.redis.ping())
        except (RedisError, OSError) as exc:
            logger.warning("Redis ping failed: %s", exc)
            return False

    async def disconnect(self):
        """
        Redis 연결 종료
        """
        if self.redis:
            await self.redis.aclose()
            self.redis = None
            logger.info("Redis 연결 종료")
        
    def _recommendation_cache_key(
        self, user_id: int, version: int, top_k: int, apply_mmr: bool, model_version: str
    ) -> str:
        return f"recommendation:{model_version}:v{version}:{user_id}:{top_k}:{int(apply_mmr)}"

    async def get_recommendation_version(self, user_id: int) -> int:
        """
        사용자별 추천 캐시 세대(generation) 번호.

        평점 변경 시 invalidate_user_cache()가 이 값을 증가시킴. 캐시 키에
        이 버전을 포함시키면, "캐시 조회 시점의 버전"으로 쓴 글은 그 이후
        버전이 올라가도 다시 읽히지 않고 TTL로 자연스럽게 소멸함 - 기존의
        SCAN+DELETE 방식보다 쓰기 경합(매 평점 변경마다 키스페이스 스캔)도 없고,
        "추천 계산 중에 평점이 바뀌어 캐시 삭제 후 오히려 stale 결과가 다시
        캐싱되는" TOCTOU 레이스도 발생하지 않음.
        """
        if not self.redis:
            return 0
        try:
            value = await self.redis.get(f"rec_version:{user_id}")
            return int(value) if value else 0
        except Exception as e:
            logger.error(f"캐시 버전 조회 오류: {e}")
            return 0

    async def get_recommendation_cache(
        self, user_id: int, version: int, top_k: int, apply_mmr: bool, model_version: str
    ) -> Optional[dict]:
        """
        추천 결과 캐싱 조회

        Args:
            user_id: 사용자 ID
            version: get_recommendation_version()으로 조회한 현재 캐시 세대 번호
            top_k: 요청한 추천 개수 (캐시 키에 포함되어야 함)
            apply_mmr: MMR 다양성 적용 여부 (캐시 키에 포함되어야 함)
            model_version: 현재 로드된 추천 모델 버전 (캐시 키에 포함되어야 함 - 모델을
                           교체해도 이전 모델로 계산된 결과가 TTL 동안 계속 반환되는 것을 방지)

        Return:
            캐싱된 추천결과 또는 None
        """
        if not self.redis:
            return None

        try :
            key = self._recommendation_cache_key(user_id, version, top_k, apply_mmr, model_version)
            data = await self.redis.get(key)

            if data:
                logger.info(f"캐싱 히트 : user_id = {user_id}")
                metrics.cache_hits.inc()
                return json.loads(data)
            logger.info(f"캐싱 미스 : user_id={user_id}")
            metrics.cache_misses.inc()
            return None
        except Exception as e :
            logger.error(f"캐싱 조회 오류 : {e}")
            return None

    async def set_recommendation_cache(
        self,
        user_id: int,
        recommendations: dict,
        version: int,
        top_k: int,
        apply_mmr: bool,
        model_version: str,
        ttl: int = 3600 # 1시간
    ):
        """_summary_

        Args:
            user_id : 사용자 ID
            recommendations : 추천 결과
            version: 추천 계산을 "시작할 때" 조회했던 캐시 세대 번호(끝난 뒤 다시
                     조회하면 안 됨 - 그 사이 평점이 바뀌어 버전이 올랐을 수 있음)
            top_k: 요청한 추천 개수 (캐시 키에 포함되어야 함)
            apply_mmr: MMR 다양성 적용 여부 (캐시 키에 포함되어야 함)
            model_version: 현재 로드된 추천 모델 버전 (캐시 키에 포함되어야 함)
            ttl : 캐시 유효 시간(초)
        """

        if not self.redis:
            return None

        try :
            key = self._recommendation_cache_key(user_id, version, top_k, apply_mmr, model_version)
            await self.redis.setex(
                key,
                ttl,
                json.dumps(recommendations, ensure_ascii=False)
            )
            logger.info(f"캐시 저장 : user_id = {user_id}, ttl={ttl}s")

        except Exception as e :
            logger.error(f"캐시 저장 오류: {e}")

    async def invalidate_user_cache(self, user_id: int) :
        """
        사용자의 추천 캐시를 무효화.

        키를 직접 찾아 지우는 대신 세대 번호를 증가시킴 - 그 유저의 기존 캐시
        엔트리는 전부 "이전 버전" 키가 되어 더 이상 조회되지 않고 TTL로 소멸함.

        Args:
            user_id: 사용자 ID
        """

        if not self.redis:
            return

        try :
            new_version = await self.redis.incr(f"rec_version:{user_id}")
            logger.info(f"캐시 세대 증가: user_id={user_id}, version={new_version}")
        except Exception as e :
            logger.error(f"캐시 무효화 오류: {e}")
            
    async def start_session(self, key: str, ttl: int) -> bool:
        if not self.redis:
            return False
        try:
            return bool(await self.redis.set(key, "1", nx=True, ex=ttl))
        except RedisError:
            logger.exception("Session creation failed")
            return False

    async def session_active(self, key: str, extend_ttl: Optional[int] = None) -> bool:
        if not self.redis:
            raise RedisUnavailableError()
        try:
            if extend_ttl is None:
                return bool(await self.redis.exists(key))
            # GT returns false for both missing keys and already-longer TTLs.
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.expire(key, extend_ttl, gt=True)
                pipe.exists(key)
                _, exists = await pipe.execute()
                return bool(exists)
        except RedisError as exc:
            raise RedisUnavailableError() from exc

    async def blacklist_tokens(
        self, tokens: list[tuple[str, int]], *, session_key: str
    ) -> bool:
        """
        여러 토큰의 (jti, exp)를 하나의 Redis 트랜잭션으로 묶어 무효화함.

        개별 요청 사이에 연결이 끊겨 access만 무효화되고 refresh가
        남는 부분 성공을 방지함. 모든 등록이 성공하면 True를 반환함.
        """
        if not self.redis or not tokens:
            return False
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                for jti, exp in tokens:
                    pipe.set(f"blacklist:jti:{jti}", "1", exat=exp)
                pipe.delete(session_key)
                results = await pipe.execute()
                # A concurrent logout may already have deleted the session.
                return all(results[:-1])
        except RedisError:
            logger.exception("토큰 일괄 무효화 실패")
            return False

    async def blacklist_token(self, jti: str, exp: int) -> bool:
        """
        JWT 토큰 무효화 등록 (로그아웃 / 리프레시 로테이션)

        원문 토큰 전체가 아닌 토큰의 jti(고유 ID)만 키로 사용함
        (Redis에 민감한 원문 토큰 문자열을 그대로 저장하지 않기 위함).

        Args:
            jti (str): JWT의 고유 ID 클레임
            exp (int): 만료 시간 (Unix timestamp)

        Returns:
            bool: 실제로 블랙리스트 등록에 성공했는지 여부.
                  호출자(로그아웃/리프레시)는 False인 경우 "무효화됐다"고
                  사용자에게 거짓 응답하지 않아야 함.
        """

        if not self.redis:
            logger.warning(f"토큰 무효화 실패 (Redis 미연결): jti={jti}")
            return False

        try :
            key = f"blacklist:jti:{jti}"
            ttl = exp - int(time.time())

            if ttl > 0 :
                await self.redis.setex(key, ttl, "1")
                logger.info(f"토큰 블랙리스트 등록: jti={jti}, ttl={ttl}s")
            return True

        except Exception as e :
            logger.error(f"토큰 블랙리스트 오류: jti={jti}, error={e}")
            return False

    async def is_token_blacklisted(self, jti: str) -> bool:
        """
        토큰이 무효화됐는지 확인 (매 인증 요청마다 호출됨).

        Redis 장애 시에는 fail-closed함: 확인 자체가 불가능하면 RedisUnavailableError를
        던져 호출자(get_current_user)가 인증을 거부하게 함. 이전에는 fail-open(False
        반환)이었는데, 로그아웃/리프레시 로테이션은 이미 fail-closed로 처리하면서 access
        token 인증만 fail-open으로 남아있어 정책이 일관되지 않았음 - 이미 로그아웃된
        토큰이 Redis 장애 동안 다시 통과할 수 있는 구멍이었음. Redis 장애 시 인증 API
        전체가 막히는 비용은 감수하기로 함 (관리자 권한 토큰도 동일하게 취급되는 점,
        로그아웃의 의미 보장을 우선함).

        Args:
            jti (str): JWT의 고유 ID 클레임

        Returns:
            bool: 블랙리스트 여부

        Raises:
            RedisUnavailableError: 블랙리스트 여부를 확인할 수 없을 때
        """

        if not self.redis:
            logger.warning(f"토큰 무효화 확인 불가 (Redis 미연결, fail-closed): jti={jti}")
            raise RedisUnavailableError("Redis에 연결되어 있지 않습니다")

        try :
            key = f"blacklist:jti:{jti}"
            exists = await self.redis.exists(key)
            return exists > 0
        except RedisUnavailableError:
            raise
        except Exception as e :
            logger.warning(f"블랙리스트 확인 오류 (fail-closed): jti={jti}, error={e}")
            raise RedisUnavailableError("블랙리스트 확인 중 오류가 발생했습니다") from e

    async def claim_jti_once(self, jti: str, exp: int) -> bool:
        """
        리프레시 토큰 로테이션을 위한 원자적 "1회용 사용" 처리.

        SET NX로 "이 jti가 이미 소비(회전)됐는지" 확인과 등록을 한 번에 원자적으로
        수행함 (is_token_blacklisted로 확인 후 blacklist_token으로 등록하는 방식은
        두 호출 사이에 동시 요청이 끼어들 수 있는 TOCTOU 레이스가 있음).

        Redis 장애 시에는 fail-closed(False 반환)함 - 리프레시 로테이션은 보안에
        민감하고 빈도가 낮은 작업이라, 재사용 방지를 보장할 수 없는 상태에서 조용히
        통과시키는 것보다는 요청을 거부하는 편이 안전함.

        Args:
            jti (str): JWT의 고유 ID 클레임
            exp (int): 만료 시간 (Unix timestamp)

        Returns:
            bool: True면 "최초 소비" (로테이션 진행 가능), False면 "이미 소비됨
                  (재사용 시도)" 또는 Redis 장애로 확인 불가.
        """

        if not self.redis:
            logger.warning(f"리프레시 로테이션 거부 (Redis 미연결, fail-closed): jti={jti}")
            return False

        try :
            key = f"blacklist:jti:{jti}"
            ttl = max(exp - int(time.time()), 1)
            claimed = await self.redis.set(key, "1", nx=True, ex=ttl)
            return bool(claimed)
        except Exception as e :
            logger.error(f"리프레시 로테이션 확인 오류 (fail-closed): jti={jti}, error={e}")
            return False

    async def record_recommendations_shown(
        self, user_id: int, movie_strategy_map: dict, ttl: int = 7 * 24 * 60 * 60
    ) -> None:
        """
        추천으로 보여준 영화 id -> 전략을 기록함 (참여도/전환 측정용).

        나중에 사용자가 그 영화를 평가하면(create_rating), 이 기록을 조회해서
        "추천이 실제로 전환으로 이어졌는지"를 셀 수 있음.

        영화 하나당 별도의 키(rec_shown:{user_id}:{movie_id})로 저장하고 각각
        독립적인 TTL을 둠 - 처음에 해시 하나(rec_shown:{user_id})에 전부 넣고
        조회할 때마다 EXPIRE로 해시 전체의 TTL을 갱신하는 방식을 썼었는데, 그러면
        (1) HSET이 필드를 "병합"만 하지 "교체"하지 않아서 활성 사용자가 호출할
        때마다 다른 top_k로 본 영화들이 계속 누적돼 사실상 카탈로그 전체로
        불어날 수 있고, (2) EXPIRE가 해시 전체에 걸리기 때문에 몇 달 전에 한 번
        본 영화도 최근에 추천을 다시 받기만 하면 TTL이 계속 갱신되어 "최근 노출"
        이라는 의미가 깨짐. 키별 TTL을 쓰면 각 노출이 정확히 7일 뒤 개별적으로
        사라짐.

        Redis 장애 시 조용히 넘어감 (참여도 측정은 부가 기능이라 추천 응답
        자체를 막을 이유가 없음)
        """
        if not self.redis or not movie_strategy_map:
            return
        try:
            async with self.redis.pipeline(transaction=True) as pipe:
                for movie_id, strategy in movie_strategy_map.items():
                    pipe.set(f"rec_shown:{user_id}:{movie_id}", strategy, ex=ttl)
                await pipe.execute()
        except Exception as e:
            logger.warning(f"추천 노출 기록 오류 (무시): user_id={user_id}, error={e}")

    async def consume_shown_recommendation(self, user_id: int, movie_id: int) -> Optional[str]:
        """
        이 영화가 최근 이 사용자에게 추천으로 노출된 적 있다면, 그 전략을 반환하고
        기록을 지움(소비함). 지우는 이유: 평가 -> 삭제 -> 재평가를 반복해도 같은
        노출 기록으로 전환이 중복 집계되지 않게 하기 위함
        """
        if not self.redis:
            return None
        try:
            key = f"rec_shown:{user_id}:{movie_id}"
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.get(key)
                pipe.delete(key)
                value, _ = await pipe.execute()
            return value
        except Exception as e:
            logger.warning(f"추천 노출 조회 오류 (무시): user_id={user_id}, error={e}")
            return None

    async def create_one_time_token(self, prefix: str, token: str, value: str, ttl: int) -> bool:
        """
        비밀번호 재설정/이메일 인증처럼 "1회용 토큰 -> 값" 매핑이 필요한 흐름에서
        공통으로 씀. value는 호출하는 쪽에서 정하는 임의의 문자열(예: 비밀번호
        재설정은 발급 시점의 token_version까지 같이 묶어서 "{user_id}:{token_version}"
        형태로 저장함 - 나중에 그 토큰을 쓸 때 그 사이 다른 재설정이 먼저 일어나지
        않았는지 확인할 수 있게 함). NX로 생성해서(토큰 문자열 자체는
        secrets.token_urlsafe로 만들어 충돌 가능성이 무시할 수준이지만) 혹시 모를
        덮어쓰기를 방지함.

        Redis 장애 시 False 반환(fail-closed) - 토큰을 저장 못 했는데 "메일을
        보냈다"고 해버리면, 사용자는 링크를 받고도 영원히 쓸 수 없는 토큰을
        갖게 됨
        """
        if not self.redis:
            logger.warning(f"1회용 토큰 생성 실패 (Redis 미연결): prefix={prefix}")
            return False
        try:
            key = f"{prefix}:{token}"
            created = await self.redis.set(key, value, nx=True, ex=ttl)
            return bool(created)
        except Exception as e:
            logger.error(f"1회용 토큰 생성 오류: prefix={prefix}, error={e}")
            return False

    async def consume_one_time_token(self, prefix: str, token: str) -> Optional[str]:
        """토큰을 조회하고 동시에 삭제함(1회용 소비) - 유효하면 저장했던 값, 아니면 None"""
        if not self.redis:
            return None
        try:
            key = f"{prefix}:{token}"
            async with self.redis.pipeline(transaction=True) as pipe:
                pipe.get(key)
                pipe.delete(key)
                value, _ = await pipe.execute()
            return value
        except Exception as e:
            logger.error(f"1회용 토큰 소비 오류: prefix={prefix}, error={e}")
            return None

    async def claim_cooldown(self, key: str, ttl: int) -> bool:
        """
        쿨다운 키를 원자적으로 선점함 - 이미 선점되어 있으면 False(쿨다운 중),
        처음이면 True를 반환하고 ttl 동안 키를 잠금. 비밀번호 재설정/이메일 인증
        메일을 특정 수신자에게 짧은 시간 안에 반복 발송(스팸)하는 것을 막는 데 씀.

        Redis 장애 시 True(통과) - 쿨다운은 어뷰징 완화용 부가 기능이라, Redis
        장애가 핵심 기능(메일 발송 요청 자체)을 막으면 안 됨
        """
        if not self.redis:
            return True
        try:
            claimed = await self.redis.set(key, "1", nx=True, ex=ttl)
            return bool(claimed)
        except Exception as e:
            logger.warning(f"쿨다운 확인 오류 (통과): key={key}, error={e}")
            return True

redis_client = RedisClient()
