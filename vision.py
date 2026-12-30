"""Convert six landmarks per eye into one feature, using the original formula."""
import math

LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]

def point(landmarks, index, width, height):
    """Convert a normalized MediaPipe point to pixel coordinates."""
    p = landmarks[index]
    return int(p.x * width), int(p.y * height)

def distance(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])

def eye_aspect_ratio(landmarks, indexes, width, height):
    """Calculate EAR: a smaller value usually means a more closed eye."""
    p = [point(landmarks, i, width, height) for i in indexes]
    horizontal = distance(p[0], p[3])

    if horizontal == 0:
        return None

    vertical_one = distance(p[1], p[5])
    vertical_two = distance(p[2], p[4])
    return (vertical_one + vertical_two) / (2 * horizontal)

def get_eye_value(landmarks, width, height):
    left = eye_aspect_ratio(landmarks, LEFT_EYE, width, height)
    right = eye_aspect_ratio(landmarks, RIGHT_EYE, width, height)
    if left is None or right is None:
        return None
    return (left + right) / 2

