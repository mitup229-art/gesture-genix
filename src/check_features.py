"""check_features.py — Phase 2: Verify that 42 normalized features are extracted cleanly."""

import cv2

import config
from landmark_utils import get_hand_results, draw_landmarks, features_from_result


def main() -> None:
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    print("[INFO] Show your hand to the camera. Press 'q' in the window to quit.\n")
    frame_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = get_hand_results(frame_rgb)

        if results.hand_landmarks:
            for hand_lm in results.hand_landmarks:
                draw_landmarks(frame, hand_lm)

            frame_count += 1
            if frame_count % 15 == 0:
                feats = features_from_result(results)
                if feats is not None:
                    ok_shape = feats.shape == (config.NUM_FEATURES,)
                    print(
                        f"Features shape: {feats.shape} "
                        f"({'OK' if ok_shape else 'INVALID'}) | "
                        f"wrist=({feats[0]:.2f}, {feats[1]:.2f}) | "
                        f"min={feats.min():.2f} max={feats.max():.2f}"
                    )
        else:
            cv2.putText(frame, "No hand", (10, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.9, (180, 180, 180), 2)

        cv2.imshow("Check Features", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print("\n[INFO] Done.")


if __name__ == "__main__":
    main()
