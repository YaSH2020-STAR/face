import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict
import time
import csv
from datetime import datetime
import os
from pathlib import Path

class PeopleCounter:
    def __init__(self, video_source=0, confidence=0.45, output_folder=None):
        """
        Initialize the people counter system with optimized settings
        """
        self.video_source = video_source
        self.confidence = confidence
        
        # Set output folder
        if output_folder is None:
            desktop = Path.home() / "Desktop"
            self.output_folder = desktop / "Face"
        else:
            self.output_folder = Path(output_folder)
        
        self.output_folder.mkdir(parents=True, exist_ok=True)
        print(f"Output folder: {self.output_folder}")
        
        # Load YOLO model - use smaller model for speed
        print("Loading YOLO model...")
        self.model = YOLO('yolov8n.pt')
        
        # Face detector - using more optimized settings
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        
        # IMPROVED Tracking parameters
        self.tracks = {}
        self.next_id = 0
        self.max_frames_missing = 20  # Reduced from 30 for better accuracy
        self.max_distance = 80  # Increased from 50 for better tracking
        self.min_track_length = 3  # Only count tracks seen for 3+ frames
        
        # Counting variables
        self.id_set = set()
        self.confirmed_ids = set()  # Only IDs that passed min_track_length
        self.track_frame_counts = defaultdict(int)  # How many frames each ID has been seen
        self.frame_count = 0
        
        # Entry/Exit line
        self.entry_line_y = None
        self.entry_count = 0
        self.exit_count = 0
        self.tracked_crossings = {}  # Track which IDs have crossed
        
        # Performance optimization
        self.process_every_n_frames = 1  # Process every frame for accuracy
        self.resize_factor = 1.0  # No resize by default
        
    def compute_centroid(self, bbox):
        """Compute center point of bounding box"""
        x1, y1, x2, y2 = bbox
        return (int((x1 + x2) / 2), int((y1 + y2) / 2))
    
    def euclidean_distance(self, p1, p2):
        """Calculate distance between two points"""
        return np.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)
    
    def compute_iou(self, box1, box2):
        """Compute Intersection over Union for better matching"""
        x1_1, y1_1, x2_1, y2_1 = box1
        x1_2, y1_2, x2_2, y2_2 = box2
        
        xi1 = max(x1_1, x1_2)
        yi1 = max(y1_1, y1_2)
        xi2 = min(x2_1, x2_2)
        yi2 = min(y2_1, y2_2)
        
        inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)
        
        box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
        box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
        
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0
        
        return inter_area / union_area
    
    def update_tracks(self, detections):
        """
        IMPROVED tracking with IoU + centroid distance
        """
        current_centroids = []
        current_bboxes = []
        
        for det in detections:
            bbox = det['bbox']
            centroid = self.compute_centroid(bbox)
            current_centroids.append(centroid)
            current_bboxes.append(bbox)
        
        if len(self.tracks) == 0:
            for centroid, bbox in zip(current_centroids, current_bboxes):
                self.tracks[self.next_id] = {
                    'bbox': bbox,
                    'centroid': centroid,
                    'prev_centroid': centroid,
                    'frames_missing': 0
                }
                self.id_set.add(self.next_id)
                self.track_frame_counts[self.next_id] = 1
                self.next_id += 1
            return
        
        track_ids = list(self.tracks.keys())
        matched_tracks = set()
        matched_detections = set()
        
        # Match using both IoU and centroid distance
        for det_idx, (curr_centroid, curr_bbox) in enumerate(zip(current_centroids, current_bboxes)):
            best_score = -1
            best_track_idx = -1
            
            for track_idx, track_id in enumerate(track_ids):
                if track_idx in matched_tracks:
                    continue
                
                track_info = self.tracks[track_id]
                track_centroid = track_info['centroid']
                track_bbox = track_info['bbox']
                
                # Compute combined score
                centroid_dist = self.euclidean_distance(curr_centroid, track_centroid)
                iou = self.compute_iou(curr_bbox, track_bbox)
                
                # Weighted score (IoU is more important)
                if centroid_dist < self.max_distance:
                    score = iou * 0.7 + (1 - centroid_dist / self.max_distance) * 0.3
                    
                    if score > best_score and score > 0.3:  # Threshold for matching
                        best_score = score
                        best_track_idx = track_idx
            
            if best_track_idx != -1:
                track_id = track_ids[best_track_idx]
                matched_tracks.add(best_track_idx)
                matched_detections.add(det_idx)
                
                prev_centroid = self.tracks[track_id]['centroid']
                self.tracks[track_id] = {
                    'bbox': current_bboxes[det_idx],
                    'centroid': curr_centroid,
                    'prev_centroid': prev_centroid,
                    'frames_missing': 0
                }
                self.track_frame_counts[track_id] += 1
                
                # Confirm ID after minimum frames
                if self.track_frame_counts[track_id] >= self.min_track_length:
                    self.confirmed_ids.add(track_id)
        
        # Create new tracks
        for det_idx in range(len(current_centroids)):
            if det_idx not in matched_detections:
                self.tracks[self.next_id] = {
                    'bbox': current_bboxes[det_idx],
                    'centroid': current_centroids[det_idx],
                    'prev_centroid': current_centroids[det_idx],
                    'frames_missing': 0
                }
                self.id_set.add(self.next_id)
                self.track_frame_counts[self.next_id] = 1
                self.next_id += 1
        
        # Remove old tracks
        tracks_to_remove = []
        for track_idx, track_id in enumerate(track_ids):
            if track_idx not in matched_tracks:
                self.tracks[track_id]['frames_missing'] += 1
                if self.tracks[track_id]['frames_missing'] > self.max_frames_missing:
                    tracks_to_remove.append(track_id)
        
        for track_id in tracks_to_remove:
            del self.tracks[track_id]
    
    def detect_faces_in_bbox(self, frame, bbox):
        """Detect faces within a person's bounding box"""
        x1, y1, x2, y2 = bbox
        h, w = frame.shape[:2]
        
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return 0
        
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return 0
            
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        
        faces = self.face_cascade.detectMultiScale(
            gray_roi, scaleFactor=1.15, minNeighbors=4, minSize=(20, 20)
        )
        
        return len(faces)
    
    def check_line_crossing(self, track_id):
        """Improved line crossing with hysteresis"""
        if self.entry_line_y is None:
            return
        
        # Only count confirmed tracks
        if track_id not in self.confirmed_ids:
            return
        
        track = self.tracks[track_id]
        prev_y = track['prev_centroid'][1]
        curr_y = track['centroid'][1]
        
        # Add hysteresis zone (5 pixels)
        hysteresis = 5
        
        # Check if crossed from top to bottom (entry)
        if prev_y < (self.entry_line_y - hysteresis) and curr_y > (self.entry_line_y + hysteresis):
            if track_id not in self.tracked_crossings or self.tracked_crossings[track_id] != 'entry':
                self.entry_count += 1
                self.tracked_crossings[track_id] = 'entry'
        
        # Check if crossed from bottom to top (exit)
        elif prev_y > (self.entry_line_y + hysteresis) and curr_y < (self.entry_line_y - hysteresis):
            if track_id not in self.tracked_crossings or self.tracked_crossings[track_id] != 'exit':
                self.exit_count += 1
                self.tracked_crossings[track_id] = 'exit'
    
    def process_video(self, output_video_name='output.mp4', save_csv=True):
        """Main processing loop with optimizations"""
        cap = cv2.VideoCapture(self.video_source)
        
        if not cap.isOpened():
            print(f"Error: Cannot open video source {self.video_source}")
            return
        
        # Get video properties
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video: {width}x{height} @ {fps}fps, {total_frames} frames")
        
        # Set entry line
        self.entry_line_y = height // 2
        
        # Video writer
        output_video_path = self.output_folder / output_video_name
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        writer = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        print(f"Output: {output_video_path}")
        
        # CSV writer
        csv_file = None
        csv_writer = None
        if save_csv:
            csv_path = self.output_folder / 'people_count_stats.csv'
            csv_file = open(csv_path, 'w', newline='')
            csv_writer = csv.DictWriter(
                csv_file, 
                fieldnames=['timestamp', 'frame', 'current_count', 'confirmed_count',
                           'total_unique', 'face_count', 'entry_count', 'exit_count']
            )
            csv_writer.writeheader()
            print(f"CSV: {csv_path}")
        
        print("\nProcessing... Press 'q' to quit")
        start_time = time.time()
        last_fps_time = start_time
        fps_counter = 0
        display_fps = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            self.frame_count += 1
            fps_counter += 1
            
            # Calculate FPS every second
            current_time = time.time()
            if current_time - last_fps_time >= 1.0:
                display_fps = fps_counter / (current_time - last_fps_time)
                fps_counter = 0
                last_fps_time = current_time
            
            # Run detection (optimized with lower imgsz for speed)
            results = self.model(
                frame, 
                classes=[0],  # person class only
                conf=self.confidence,
                verbose=False,
                imgsz=640  # Smaller size for speed
            )
            
            # Extract detections
            detections = []
            for result in results:
                boxes = result.boxes
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    score = float(box.conf[0])
                    
                    # Filter small detections (likely false positives)
                    bbox_area = (x2 - x1) * (y2 - y1)
                    if bbox_area > 400:  # Minimum size threshold
                        detections.append({'bbox': (x1, y1, x2, y2), 'score': score})
            
            # Update tracks
            self.update_tracks(detections)
            
            # Count faces (skip every other frame for speed)
            total_faces = 0
            if self.frame_count % 2 == 0:
                for track_id, track_info in self.tracks.items():
                    if track_id in self.confirmed_ids:
                        faces = self.detect_faces_in_bbox(frame, track_info['bbox'])
                        total_faces += faces
            
            # Check line crossings and draw
            for track_id, track_info in self.tracks.items():
                self.check_line_crossing(track_id)
                
                # Only draw confirmed tracks
                if track_id in self.confirmed_ids:
                    x1, y1, x2, y2 = track_info['bbox']
                    
                    # Green for confirmed
                    color = (0, 255, 0)
                    thickness = 2
                    
                    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
                    
                    label = f"ID:{track_id}"
                    label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
                    
                    # Background for label
                    cv2.rectangle(frame, (x1, y1 - label_size[1] - 5), 
                                (x1 + label_size[0], y1), color, -1)
                    cv2.putText(frame, label, (x1, y1 - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
            
            # Draw entry/exit line
            cv2.line(frame, (0, self.entry_line_y), (width, self.entry_line_y),
                    (0, 0, 255), 3)
            cv2.putText(frame, "ENTRY/EXIT", (width - 150, self.entry_line_y - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
            
            # Stats panel
            current_count = len([tid for tid in self.tracks.keys() if tid in self.confirmed_ids])
            
            cv2.rectangle(frame, (10, 10), (420, 230), (0, 0, 0), -1)
            cv2.rectangle(frame, (10, 10), (420, 230), (0, 255, 255), 3)
            
            stats_text = [
                f"Current People: {current_count}",
                f"Confirmed Unique: {len(self.confirmed_ids)}",
                f"Faces Visible: {total_faces}",
                f"Entries: {self.entry_count}",
                f"Exits: {self.exit_count}",
                f"Frame: {self.frame_count}/{total_frames}",
                f"FPS: {display_fps:.1f}"
            ]
            
            for i, text in enumerate(stats_text):
                cv2.putText(frame, text, (20, 45 + i * 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
            
            # Save to CSV
            if csv_writer:
                csv_writer.writerow({
                    'timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f'),
                    'frame': self.frame_count,
                    'current_count': current_count,
                    'confirmed_count': len(self.confirmed_ids),
                    'total_unique': len(self.id_set),
                    'face_count': total_faces,
                    'entry_count': self.entry_count,
                    'exit_count': self.exit_count
                })
            
            writer.write(frame)
            
            # Display (resize for screen if needed)
            display_frame = frame
            if width > 1280:
                display_frame = cv2.resize(frame, (1280, int(1280 * height / width)))
            
            cv2.imshow('CCTV People Counter', display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        # Cleanup
        elapsed = time.time() - start_time
        avg_fps = self.frame_count / elapsed if elapsed > 0 else 0
        
        print(f"\n{'='*60}")
        print(f"Processing Complete!")
        print(f"{'='*60}")
        print(f"Total frames processed: {self.frame_count}")
        print(f"Average FPS: {avg_fps:.2f}")
        print(f"Processing time: {elapsed:.2f}s")
        print(f"Current people (final): {len([t for t in self.tracks.keys() if t in self.confirmed_ids])}")
        print(f"Total confirmed unique: {len(self.confirmed_ids)}")
        print(f"Total entries: {self.entry_count}")
        print(f"Total exits: {self.exit_count}")
        print(f"\nFiles saved to: {self.output_folder}")
        print(f"{'='*60}")
        
        cap.release()
        writer.release()
        if csv_file:
            csv_file.close()
        cv2.destroyAllWindows()

# Main execution
if __name__ == "__main__":
    desktop = Path.home() / "Desktop"
    face_folder = desktop / "Face"
    
    print("="*60)
    print("CCTV People & Face Detection Counter (Optimized)")
    print("="*60)
    
    # Use your CCTV sample video
    video_path = face_folder / "VIRAT_S_010204_05_000856_000890.mp4"
    
    if not video_path.exists():
        print(f"\n⚠️  Video not found: {video_path}")
        print("\nAvailable videos in Face folder:")
        for f in face_folder.glob("*.mp4"):
            print(f"  - {f.name}")
        print("\nUsing webcam instead (camera 0)")
        video_source = 0
    else:
        print(f"\n✓ Found video: {video_path.name}")
        video_source = str(video_path)
    
    # Create counter with optimized settings
    counter = PeopleCounter(
        video_source=video_source,
        confidence=0.45  # Slightly lower for better detection
    )
    
    # Process
    counter.process_video(
        output_video_name='output_optimized.mp4',
        save_csv=True
    )
    
    print("\n✓ Done! Check Desktop/Face folder for outputs")