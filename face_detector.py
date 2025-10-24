#!/usr/bin/env python
# -*- coding: utf-8 -*-

import cv2
import mediapipe as mp

# =========================================
# 🧩 Mediapipe 초기화 (Face Mesh로 변경)
# =========================================
mp_face_mesh = mp.solutions.face_mesh
mp_drawing = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

# Face Mesh 모델 초기화
face_mesh = mp_face_mesh.FaceMesh(
    static_image_mode=False,      # 동영상 입력
    max_num_faces=2,              # 최대 얼굴 개수
    refine_landmarks=True,        # 눈, 입술 주변 랜드마크 정교화 (홍채 감지)
    min_detection_confidence=0.5, # 탐지 신뢰도
    min_tracking_confidence=0.5   # 추적 신뢰도
)

# =========================================
# 📸 카메라 연결
# =========================================
cap = cv2.VideoCapture(0)            # 기본 카메라 사용시

print("📷 카메라 스트림 시작 — ESC를 눌러 종료합니다.")

while cap.isOpened():
    success, image = cap.read()
    if not success:
        print("⚠️ 프레임을 읽지 못했습니다. 카메라 연결을 확인하세요.")
        break

    # 좌우 반전 (셀카 뷰)
    image = cv2.flip(image, 1)

    # BGR → RGB 변환
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # 얼굴 랜드마크 검출 수행
    result = face_mesh.process(image_rgb)

    # 😶 얼굴 랜드마크 표시
    # result.multi_hand_landmarks -> result.multi_face_landmarks
    if result.multi_face_landmarks:
        for face_landmarks in result.multi_face_landmarks:
            
            # 1. 얼굴 전체 촘촘한 망 (Tesselation) 그리기
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_TESSELATION, # 촘촘한 망
                landmark_drawing_spec=None, # 랜드마크 점은 그리지 않음
                connection_drawing_spec=mp_styles
                .get_default_face_mesh_tesselation_style()
            )
            
            # 2. 얼굴 윤곽선 (Contours) 그리기
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_CONTOURS, # 윤곽선
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles
                .get_default_face_mesh_contours_style()
            )
            
            # 3. 홍채 (Irises) 그리기 (refine_landmarks=True 일 때만 가능)
            mp_drawing.draw_landmarks(
                image=image,
                landmark_list=face_landmarks,
                connections=mp_face_mesh.FACEMESH_IRISES, # 홍채
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles
                .get_default_face_mesh_iris_connections_style()
            )

    # 화면 표시
    cv2.imshow('😶 MediaPipe Face Mesh', image)

    # ESC 키로 종료
    if cv2.waitKey(5) & 0xFF == 27:
        print("👋 종료합니다.")
        break

# =========================================
# 🔚 종료 처리
# =========================================
cap.release()
cv2.destroyAllWindows()