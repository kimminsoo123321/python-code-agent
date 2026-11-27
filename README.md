# Python 코드 분석 AI 에이전트

## 1. 준비물
- Python 3.11 이상
- Gemini API 키 (AI 분석/비교 실험에 필요)
- Docker Desktop (격리 실행 테스트에만 필요)

## 2. 설치 (Windows CMD)
```cmd
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. 실행
```cmd
streamlit run app.py
```

브라우저에서 Streamlit 주소가 열립니다.

## 4. Docker 실행 테스트
Docker Desktop을 설치하고 실행한 뒤 CMD에서 다음 명령을 실행해 Docker가 준비됐는지 확인합니다.
```cmd
docker version
```
처음 실행할 때 `python:3.12-slim` 이미지가 자동으로 내려받아질 수 있습니다.
앱에서 "Docker 격리 환경에서 실제 실행 테스트"를 체크해야 코드가 컨테이너 안에서 실행됩니다.

## 5. 기능
- Python AST 기반 정적 분석
- Gemini가 추가 검사 항목 선택
- Gemini 코드 리뷰 및 수정 코드 제안
- Docker 컨테이너에서 선택적 실행 테스트
- SQLite 분석 기록
- 10개 예제 기반 AST/Gemini 비교 실험
- Markdown 보고서 및 CSV 결과 다운로드

## 6. 안전 및 개인정보
- 사용자가 입력한 코드는 AI 분석 시 Gemini API로 전송됩니다.
- API 키는 앱의 SQLite 데이터베이스에 저장하지 않습니다.
- 입력 코드와 분석 결과는 `analysis_history.db`에 로컬 저장될 수 있습니다.
- Docker 설정은 네트워크 차단, 메모리/CPU/PID 제한, 읽기 전용 파일시스템 등으로 위험을 줄입니다.
  그러나 컨테이너는 완벽한 보안 경계가 아니므로 신뢰할 수 없는 코드를 실행하지 마세요.
- Docker가 없으면 실행 테스트를 생략할 수 있으며, 앱은 정적 분석과 AI 분석을 계속 사용할 수 있습니다.
- 연구 결과는 실제 측정값만 기록하고, 10개 사례만으로 일반적인 성능을 단정하지 마세요.

## 7. 모델
기본 모델은 `gemini-3.8-flash`입니다. 계정/지역/모델 접근 상태에 따라 사용할 수 없으면
`app.py`의 `MODEL_NAME` 값을 Google AI Studio에서 현재 사용 가능한 Flash 모델명으로 변경하세요.
