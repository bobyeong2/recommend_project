pipeline {
    agent any

    options {
        // 동시에 두 빌드가 같은 color를 "현재"로 읽고 서로 충돌하는 배포를
        // 하지 않도록 함
        disableConcurrentBuilds()
    }

    environment {
        DEPLOY_SERVER = 'deploy@deploy-server'
        DEPLOY_DIR = '/home/deploy/bob_project'
        SSH_KEY = credentials('deploy-server-key')
        // Jenkins Credentials에 'test-database-url', 'test-secret-key'를 등록해야 합니다.
        // (레포지토리 .github/workflows/ci.yml의 테스트 환경 설정과 동일한 용도 - 테스트 전용이며
        // 운영 배포에는 쓰이지 않음. 운영 비밀값은 배포 서버의 .env 파일에서만 옴)
        DATABASE_URL = credentials('test-database-url')
        SECRET_KEY = credentials('test-secret-key')
        SKIP_MODEL_LOAD = 'true'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Test') {
            steps {
                echo 'Running tests...'
                sh 'pip install uv && uv sync --frozen'
                sh 'uv run pytest tests/ -v --tb=short'
            }
        }

        stage('Determine Current Color') {
            steps {
                script {
                    // returnStatus를 쓰지 않음: SSH 연결 실패/권한 오류/파일 없음 등
                    // 어떤 이유로든 이 sh 스텝이 0이 아닌 종료 코드를 내면 Jenkins가
                    // 즉시 스텝/스테이지/빌드를 실패시킴 (fail-closed). "실패하면
                    // green이 현재라고 가정" 같은 추측을 하지 않음.
                    def output = sh(
                        script: """
                            ssh -i ${SSH_KEY} -p 2222 ${DEPLOY_SERVER} \
                            'cat ${DEPLOY_DIR}/nginx/active/upstream.conf'
                        """,
                        returnStdout: true
                    ).trim()

                    if (output == 'server bob_app_blue:8000;') {
                        env.CURRENT_COLOR = 'blue'
                        env.DEPLOY_COLOR = 'green'
                    } else if (output == 'server bob_app_green:8000;') {
                        env.CURRENT_COLOR = 'green'
                        env.DEPLOY_COLOR = 'blue'
                    } else {
                        // 두 유효 값 중 어느 것도 아니면 무엇이 활성인지 알 수 없으므로
                        // 추측하지 않고 빌드를 중단함
                        error "Cannot determine current color unambiguously. Remote nginx/active/upstream.conf contained: '${output}'"
                    }

                    echo "Current: ${env.CURRENT_COLOR}, Deploy to: ${env.DEPLOY_COLOR}"
                }
            }
        }

        stage('Deploy') {
            steps {
                script {
                    // 이 지점 이후의 실패는 "배포 시도 중 실패"이므로 post{failure{}}가
                    // 롤백을 시도해야 함을 표시함
                    env.REACHED_DEPLOY = 'true'

                    sh """
                        ssh -i ${SSH_KEY} -p 2222 ${DEPLOY_SERVER} \
                        'cd ${DEPLOY_DIR} && ./scripts/deploy.sh ${env.DEPLOY_COLOR} ${env.GIT_COMMIT}'
                    """
                }
            }
        }

        stage('Switch Traffic') {
            steps {
                script {
                    sh """
                        ssh -i ${SSH_KEY} -p 2222 ${DEPLOY_SERVER} \
                        'cd ${DEPLOY_DIR} && ./scripts/switch_traffic.sh ${env.DEPLOY_COLOR}'
                    """
                }
            }
        }

        stage('Verify Cutover') {
            steps {
                script {
                    // nginx 리로드 성공 신호(switch_traffic.sh의 종료 코드)만으로는
                    // 실제로 요청이 새 컬러로 가고 있는지 보장하지 않음. 이전 컬러를
                    // 내리기 전에 nginx를 통해 실제로 응답이 오는지 한 번 더 확인함.
                    sh '''
                        ssh -i "$SSH_KEY" -p 2222 "$DEPLOY_SERVER" bash -s -- "$DEPLOY_COLOR" <<'REMOTE'
                        set -euo pipefail
                        response=$(curl -sS --connect-timeout 2 --max-time 5 -w '\\n%{http_code}' http://localhost:8100/health)
                        status=$(echo "$response" | tail -n 1)
                        [ "$status" = "200" ]
                        color=$(echo "$response" | sed -n 's/.*"color"[[:space:]]*:[[:space:]]*"\\([^"]*\\)".*/\\1/p')
                        [ "$color" = "$1" ]
REMOTE
                    '''
                }
            }
        }

        stage('Stop Old Container') {
            steps {
                script {
                    sh """
                        ssh -i ${SSH_KEY} -p 2222 ${DEPLOY_SERVER} \
                        'cd ${DEPLOY_DIR} && docker compose -f docker-compose.blue-green.yml stop bob_app_${env.CURRENT_COLOR}'
                    """
                }
            }
        }
    }

    post {
        failure {
            script {
                // Test 단계나 color 판별 단계에서 실패한 경우 애초에 배포를 시도한 적이
                // 없으므로, 그 상태에 대고 rollback.sh를 돌리는 건 의미가 없고 오히려
                // 혼란만 줌. Deploy 스테이지에 실제로 진입한 경우에만 롤백을 시도함.
                if (env.REACHED_DEPLOY == 'true') {
                    echo "Deployment failed after reaching Deploy stage - rolling back to ${env.CURRENT_COLOR}"
                    sh """
                        ssh -i ${SSH_KEY} -p 2222 ${DEPLOY_SERVER} \
                        'cd ${DEPLOY_DIR} && ./scripts/rollback.sh ${env.DEPLOY_COLOR}'
                    """
                } else {
                    echo "Failure occurred before any deployment attempt (Test / color detection) - no rollback needed"
                }
            }
        }
        success {
            echo "Deployment successful!"
        }
    }
}
