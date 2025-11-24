import cv2
import numpy as np
import os

print("\n[1/4] Loading face detection model...")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

if face_cascade.empty():
    print("Error: Could not load face detection model!")
    exit()

print("Face detection model loaded successfully!")

def detect_faces(image):
    
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    
    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,      
        minNeighbors=5,       
        minSize=(30, 30),     
        flags=cv2.CASCADE_SCALE_IMAGE
    )
    
    return faces


def blur_faces(image, faces, blur_amount=51):
    
    result = image.copy()
    
    for (x, y, w, h) in faces:
        
        face_region = result[y:y+h, x:x+w]
        
        blurred_face = cv2.GaussianBlur(face_region, (blur_amount, blur_amount), 0)
        
        result[y:y+h, x:x+w] = blurred_face
    
    return result


def draw_face_boxes(image, faces):
   
    result = image.copy()
    
    for (x, y, w, h) in faces:
        
        cv2.rectangle(result, (x, y), (x+w, y+h), (0, 255, 0), 2)
        
        cv2.putText(result, 'Face', (x, y-10), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
    
    return result



def process_image(image_path, output_path='output_blurred.jpg', blur_amount=51, show_boxes=False):
   
    print(f"\n[2/4] Processing image: {image_path}")
    
    # Read image
    image = cv2.imread(image_path)
    
    if image is None:
        print(f"Error: Could not read image from {image_path}")
        return
    
    print(f"Image loaded: {image.shape[1]}x{image.shape[0]} pixels")
    
    print("\n[3/4] Detecting faces...")
    faces = detect_faces(image)
    
    print(f"Found {len(faces)} face(s)")
    
    if len(faces) == 0:
        print("No faces detected in the image")
        return
    
    print("\n[4/4] Applying blur effect...")
    blurred_image = blur_faces(image, faces, blur_amount)
    
    if show_boxes:
        blurred_image = draw_face_boxes(blurred_image, faces)
    
    cv2.imwrite(output_path, blurred_image)
    print(f"Blurred image saved: {output_path}")
    
    display_results(image, blurred_image, faces)


def display_results(original, blurred, faces):
    
    original_with_boxes = draw_face_boxes(original, faces)
    
    
    max_width = 800
    if original.shape[1] > max_width:
        scale = max_width / original.shape[1]
        new_width = int(original.shape[1] * scale)
        new_height = int(original.shape[0] * scale)
        original_with_boxes = cv2.resize(original_with_boxes, (new_width, new_height))
        blurred = cv2.resize(blurred, (new_width, new_height))
    
    
    combined = np.hstack([original_with_boxes, blurred])
    
    
    cv2.putText(combined, 'Original (with detection)', (10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    cv2.putText(combined, 'Blurred Faces', (original_with_boxes.shape[1] + 10, 30), 
               cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
    
    
    cv2.imshow('Face Blur - Press any key to close', combined)
    cv2.waitKey(0)
    cv2.destroyAllWindows()



def process_video(video_path=0, output_path='output_video.avi', blur_amount=51):
    
    print(f"\n[2/4] Opening video source...")
    
    
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"Error: Could not open video source")
        return
    
    
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    print(f"Video opened: {width}x{height} @ {fps}fps")
    
    writer = None
    if output_path and video_path != 0:
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
        writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    print("\n[3/4] Processing video... (Press 'q' to quit)")
    
    frame_count = 0
    
    while True:
        
        ret, frame = cap.read()
        
        if not ret:
            break
        
        frame_count += 1
        
        
        faces = detect_faces(frame)
        
        
        if len(faces) > 0:
            frame = blur_faces(frame, faces, blur_amount)
        
        
        info_text = f"Faces: {len(faces)} | Frame: {frame_count}"
        cv2.putText(frame, info_text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        
        if writer:
            writer.write(frame)
        
        
        cv2.imshow('Face Blur - Press Q to quit', frame)
        
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    
    cap.release()
    if writer:
        writer.release()
        print(f"\nVideo saved: {output_path}")
    
    cv2.destroyAllWindows()
    print(f"Processed {frame_count} frames")



def main():
    
    print("\n1. Process Image")
    print("2. Process Video File")
    print("3. Process Webcam (Real-time)")
    print("4. Exit")
    
    choice = input("\nEnter your choice (1-4): ")
    
    if choice == '1':
        
        image_path = input("\nEnter image path (or press Enter for default 'test.jpg'): ").strip()
        if not image_path:
            image_path = 'test.jpg'
        
        blur_amount = input("Enter blur amount (default 51, must be odd): ").strip()
        blur_amount = int(blur_amount) if blur_amount else 51
        
        if blur_amount % 2 == 0:
            blur_amount += 1
            print(f"⚠ Blur amount adjusted to {blur_amount} (must be odd)")
        
        process_image(image_path, blur_amount=blur_amount)
    
    elif choice == '2':
       
        video_path = input("\nEnter video path: ").strip()
        
        blur_amount = input("Enter blur amount (default 51): ").strip()
        blur_amount = int(blur_amount) if blur_amount else 51
        
        if blur_amount % 2 == 0:
            blur_amount += 1
        
        process_video(video_path, blur_amount=blur_amount)
    
    elif choice == '3':
       
        print("\nStarting webcam... Press 'q' to quit")
        
        blur_amount = input("Enter blur amount (default 51): ").strip()
        blur_amount = int(blur_amount) if blur_amount else 51
        
        if blur_amount % 2 == 0:
            blur_amount += 1
        
        process_video(0, output_path=None, blur_amount=blur_amount)
    
    elif choice == '4':
        print("\nGoodbye!")
        return
    
    else:
        print("\nInvalid choice!")


if __name__ == "__main__":
   
    main()
