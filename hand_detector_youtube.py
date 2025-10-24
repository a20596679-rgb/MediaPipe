#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import mediapipe as mp
import pafy  # YouTube 영상 로드를 위해 pafy 추가

# =========================================
# 🧩 Mediapipe 초기화 (Hands로 변경)
# =========================================
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# Hands 모델 초기화
hands = mp_hands.Hands(
    static_image_mode=False,      # 동영상 입력
    max_num_hands=2,              # 최대 손 개수
    min_detection_confidence=0.5, # 탐지 신뢰도
    min_tracking_confidence=0.5   # 추적 신뢰도
)

# =========================================
# 📺 YouTube 영상 연결
# =========================================
# 분석할 YouTube 영상 URL (예시 URL)
url = 'https://www.youtube.com/watch?v=9bZkp7q19f0' 
video = pafy.new(url)
best = video.getbest(preftype='mp4') # 가장 좋은 화질의 mp4 스트림 선택

cap = cv2.VideoCapture(best.url) # pafy로 얻은 스트림 URL 사용

if not cap.isOpened():
    print("⚠️ YouTube 스트림을 열 수 없습니다. URL이나 pafy 설정을 확인하세요.")
    exit()

print("📺 YouTube 스트림 시작 — ESC를 눌러 종료합니다.")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("✅ 영상 처리가 완료되었습니다.")
        break

    # ⚠️ 동영상이므로 좌우 반전(cv2.flip)을 제거합니다.

    # BGR → RGB 변환
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 성능 향상을 위해 이미지를 읽기 전용으로 설정 (선택 사항)
    image_rgb.flags.writeable = False
    
    # 손 검출 수행
    result = hands.process(image_rgb)

    # 이미지를 다시 쓰기 가능으로 설정
    image_rgb.flags.writeable = True
    # RGB -> BGR 변환 (OpenCV 표사용)
    image = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

    # 🖐️ 손 랜드마크 표시
    # result.multi_face_landmarks -> result.multi_hand_landmarks
    if result.multi_hand_landmarks:
        for hand_landmarks in result.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                image,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS, # 손가락 관절 연결
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style()
            )

    # 화면 표시
    cv2.imshow('🖐️ MediaPipe Hands on YouTube', image)

    # ESC 키로 종료
    if cv2.waitKey(5) & 0xFF == 27:
        print("👋 종료합니다.")
        break

# =========================================
# 🔚 종료 처리
# =========================================
cap.release()
cv2.destroyAllWindows()