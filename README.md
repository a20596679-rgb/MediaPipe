# MEDIAPIPE 실습파일에 대한 설명
위 소스코드실행을 위해선  
python.exe -m pip install --upgrade pip  
pip install -r requirements.txt   
를 터미널에 입력해야함

## hand_detector.py
- 카메라를 통해 손 인식

## face_detector.py
- hand_detector.py를 토대로
- Gemini를 이용해 얼굴인식으로 변환한 코드

## hand_detector_youtube.py
- youtube영상의 링크를 넣으면 손인식을 진행
- 사전에 pip install yt-dlp 반드시 필요

## selfie_segmentation.py
- 사람 얼굴을 인식해 얼굴을 제외한
- 배경을 블러처리하는 코드