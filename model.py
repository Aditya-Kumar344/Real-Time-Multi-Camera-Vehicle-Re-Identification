import cv2
import torch
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque
import torchvision.models as models
import torchvision.transforms as transforms
from pathlib import Path
import time
import threading
from queue import Queue
from sklearn.preprocessing import normalize

class SharedVehicleGallery:
    """Enhanced shared gallery with multi-modal features"""
    def __init__(self, reid_threshold=0.55, same_camera_threshold=0.75):
        self.gallery = {}  # global_id -> vehicle data
        self.lock = threading.Lock()
        self.reid_threshold = reid_threshold
        self.same_camera_threshold = same_camera_threshold
        self.next_global_id = 1
        
        # Feature weights for matching
        self.weights = {
            'appearance': 0.35,  # Reduced weight (view-dependent)
            'color_hsv': 0.25,   # HSV color
            'color_lab': 0.20,   # LAB color (perceptually uniform)
            'motion': 0.20       # Motion trajectory (view-invariant)
        }
        
    def add_or_match(self, features_dict, camera_id, local_track_id, frame_count, bbox, metadata=None):
        """
        Match vehicle using multi-modal features
        features_dict: {
            'appearance': deep features,
            'color_hsv': HSV histogram,
            'color_lab': LAB histogram,
            'motion': motion vector (velocity, direction),
            'bbox_aspect': aspect ratio
        }
        """
        if features_dict is None or features_dict.get('appearance') is None:
            return None, False
        
        with self.lock:
            best_match_id = None
            best_similarity = 0.0
            best_confidence = 0.0
            
            # Try to match with existing vehicles
            for global_id, vehicle_data in self.gallery.items():
                is_same_camera = camera_id in vehicle_data['cameras_seen']
                base_threshold = self.same_camera_threshold if is_same_camera else self.reid_threshold
                
                # Compute multi-modal similarity
                similarity, confidence = self._compute_multimodal_similarity(
                    features_dict, vehicle_data, is_same_camera
                )
                
                # Adaptive threshold based on confidence
                adaptive_threshold = base_threshold * (0.85 + 0.15 * confidence)
                
                if similarity > adaptive_threshold and similarity > best_similarity:
                    best_similarity = similarity
                    best_match_id = global_id
                    best_confidence = confidence
            
            # If matched, update existing entry
            if best_match_id is not None:
                self._update_vehicle_entry(best_match_id, features_dict, camera_id, 
                                          local_track_id, frame_count, bbox, metadata)
                return best_match_id, True
            
            # New vehicle - add to gallery
            else:
                global_id = self._add_new_vehicle(features_dict, camera_id, 
                                                  local_track_id, frame_count, bbox, metadata)
                return global_id, False
    
    def _compute_multimodal_similarity(self, feat_dict, vehicle_data, is_same_camera):
        """Compute weighted multi-modal similarity score"""
        similarities = {}
        confidences = []
        
        # 1. Appearance similarity (deep features)
        if feat_dict.get('appearance') is not None and vehicle_data.get('appearance') is not None:
            app_sim = self._cosine_similarity(feat_dict['appearance'], vehicle_data['appearance'])
            similarities['appearance'] = max(0, app_sim)
            confidences.append(0.7 if app_sim > 0.6 else 0.3)  # Lower confidence for appearance
        
        # 2. HSV Color similarity
        if feat_dict.get('color_hsv') is not None and vehicle_data.get('color_hsv') is not None:
            hsv_sim = cv2.compareHist(feat_dict['color_hsv'], vehicle_data['color_hsv'], 
                                     cv2.HISTCMP_CORREL)
            similarities['color_hsv'] = max(0, hsv_sim)
            confidences.append(0.9 if hsv_sim > 0.7 else 0.5)
        
        # 3. LAB Color similarity
        if feat_dict.get('color_lab') is not None and vehicle_data.get('color_lab') is not None:
            lab_sim = cv2.compareHist(feat_dict['color_lab'], vehicle_data['color_lab'], 
                                     cv2.HISTCMP_CORREL)
            similarities['color_lab'] = max(0, lab_sim)
            confidences.append(0.9 if lab_sim > 0.7 else 0.5)
        
        # 4. Motion similarity (only for cross-camera)
        if not is_same_camera and feat_dict.get('motion') is not None and vehicle_data.get('motion') is not None:
            motion_sim = self._motion_similarity(feat_dict['motion'], vehicle_data['motion'])
            similarities['motion'] = motion_sim
            confidences.append(0.8 if motion_sim > 0.5 else 0.4)
        else:
            similarities['motion'] = 0.5  # Neutral for same camera
        
        # 5. Aspect ratio check (bbox shape consistency)
        if feat_dict.get('bbox_aspect') is not None and vehicle_data.get('bbox_aspect') is not None:
            aspect_diff = abs(feat_dict['bbox_aspect'] - vehicle_data['bbox_aspect'])
            if aspect_diff > 0.3:  # Too different in shape
                return 0.0, 0.0  # Reject match
        
        # Compute weighted similarity
        total_sim = 0.0
        total_weight = 0.0
        for feat_name, sim_value in similarities.items():
            weight = self.weights.get(feat_name, 0)
            total_sim += weight * sim_value
            total_weight += weight
        
        final_similarity = total_sim / total_weight if total_weight > 0 else 0.0
        avg_confidence = np.mean(confidences) if confidences else 0.5
        
        return final_similarity, avg_confidence
    
    def _cosine_similarity(self, feat1, feat2):
        """Compute cosine similarity"""
        if feat1 is None or feat2 is None:
            return 0.0
        return np.dot(feat1, feat2)
    
    def _motion_similarity(self, motion1, motion2):
        """Compare motion vectors (velocity magnitude and direction)"""
        # motion = [vx, vy, speed, direction]
        if len(motion1) < 4 or len(motion2) < 4:
            return 0.5
        
        # Compare speed (normalized difference)
        speed1, speed2 = motion1[2], motion2[2]
        speed_sim = 1.0 - min(abs(speed1 - speed2) / (max(speed1, speed2) + 1e-6), 1.0)
        
        # Compare direction (angle difference)
        dir1, dir2 = motion1[3], motion2[3]
        angle_diff = abs(dir1 - dir2)
        angle_diff = min(angle_diff, 360 - angle_diff)  # Handle wrap-around
        direction_sim = 1.0 - (angle_diff / 180.0)
        
        # Weighted combination
        return 0.4 * speed_sim + 0.6 * direction_sim
    
    def _update_vehicle_entry(self, global_id, features_dict, camera_id, local_track_id, 
                             frame_count, bbox, metadata):
        """Update existing vehicle entry with temporal smoothing"""
        vehicle = self.gallery[global_id]
        
        # Update cameras and tracking info
        vehicle['cameras_seen'].add(camera_id)
        vehicle['last_seen'] = frame_count
        vehicle['last_camera'] = camera_id
        vehicle['local_tracks'][camera_id] = local_track_id
        vehicle['bbox'] = bbox
        
        # Update features with exponential moving average (EMA)
        alpha = 0.3  # Weight for new observation
        
        if features_dict.get('appearance') is not None:
            if vehicle.get('appearance') is not None:
                vehicle['appearance'] = (1 - alpha) * vehicle['appearance'] + alpha * features_dict['appearance']
                vehicle['appearance'] = normalize([vehicle['appearance']])[0]  # Re-normalize
            else:
                vehicle['appearance'] = features_dict['appearance']
        
        # Update color histograms
        for color_key in ['color_hsv', 'color_lab']:
            if features_dict.get(color_key) is not None:
                if vehicle.get(color_key) is not None:
                    vehicle[color_key] = (1 - alpha) * vehicle[color_key] + alpha * features_dict[color_key]
                    vehicle[color_key] = cv2.normalize(vehicle[color_key], vehicle[color_key]).flatten()
                else:
                    vehicle[color_key] = features_dict[color_key]
        
        # Update motion (use recent motion for cross-camera matching)
        if features_dict.get('motion') is not None:
            vehicle['motion'] = features_dict['motion']  # Keep most recent
        
        # Update bbox aspect ratio
        if features_dict.get('bbox_aspect') is not None:
            vehicle['bbox_aspect'] = features_dict['bbox_aspect']
    
    def _add_new_vehicle(self, features_dict, camera_id, local_track_id, 
                        frame_count, bbox, metadata):
        """Add new vehicle to gallery"""
        global_id = self.next_global_id
        self.next_global_id += 1
        
        self.gallery[global_id] = {
            'appearance': features_dict.get('appearance'),
            'color_hsv': features_dict.get('color_hsv'),
            'color_lab': features_dict.get('color_lab'),
            'motion': features_dict.get('motion'),
            'bbox_aspect': features_dict.get('bbox_aspect'),
            'cameras_seen': {camera_id},
            'first_seen': frame_count,
            'last_seen': frame_count,
            'last_camera': camera_id,
            'local_tracks': {camera_id: local_track_id},
            'bbox': bbox,
            'metadata': metadata or {}
        }
        
        return global_id
    
    def get_statistics(self):
        """Get gallery statistics"""
        with self.lock:
            total_vehicles = len(self.gallery)
            multi_camera_vehicles = sum(1 for v in self.gallery.values() if len(v['cameras_seen']) > 1)
            return {
                'total_vehicles': total_vehicles,
                'multi_camera_vehicles': multi_camera_vehicles,
                'cameras': set().union(*[v['cameras_seen'] for v in self.gallery.values()]) if self.gallery else set()
            }


class EnhancedVehicleReID:
    """Enhanced Vehicle Re-ID with multi-modal features"""
    def __init__(self, device='cpu'):
        print(f"Loading Re-ID model: MobileNetV3-Large")
        
        # Deep feature extractor
        base_model = models.mobilenet_v3_large(pretrained=True)
        self.model = torch.nn.Sequential(*list(base_model.children())[:-1])
        self.model.eval()
        self.model = self.model.to(device)
        self.device = device
        
        self.transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.Resize((256, 128)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                               std=[0.229, 0.224, 0.225])
        ])
        
        print("Re-ID model loaded successfully")
    
    def extract_all_features(self, img_crop, bbox=None, prev_bbox=None):
        """Extract all feature modalities"""
        if img_crop is None or img_crop.size == 0:
            return None
        
        features_dict = {}
        
        try:
            # 1. Deep appearance features
            img_rgb = cv2.cvtColor(img_crop, cv2.COLOR_BGR2RGB)
            img_tensor = self.transform(img_rgb).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                features = self.model(img_tensor)
                if isinstance(features, tuple):
                    features = features[0]
                features = torch.flatten(features, 1).cpu().numpy().flatten()
            
            features = features / (np.linalg.norm(features) + 1e-12)
            features_dict['appearance'] = features
            
            # 2. HSV Color histogram
            hsv = cv2.cvtColor(img_crop, cv2.COLOR_BGR2HSV)
            hist_hsv = cv2.calcHist([hsv], [0, 1], None, [30, 32], [0, 180, 0, 256])
            hist_hsv = cv2.normalize(hist_hsv, hist_hsv).flatten()
            features_dict['color_hsv'] = hist_hsv
            
            # 3. LAB Color histogram (perceptually uniform)
            lab = cv2.cvtColor(img_crop, cv2.COLOR_BGR2LAB)
            hist_lab = cv2.calcHist([lab], [1, 2], None, [32, 32], [0, 256, 0, 256])
            hist_lab = cv2.normalize(hist_lab, hist_lab).flatten()
            features_dict['color_lab'] = hist_lab
            
            # 4. Motion features (if previous bbox available)
            if bbox is not None and prev_bbox is not None:
                motion = self._compute_motion(bbox, prev_bbox)
                features_dict['motion'] = motion
            else:
                features_dict['motion'] = np.array([0, 0, 0, 0])  # [vx, vy, speed, direction]
            
            # 5. Bounding box aspect ratio
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                width = x2 - x1
                height = y2 - y1
                features_dict['bbox_aspect'] = width / (height + 1e-6)
            
            return features_dict
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            return None
    
    def _compute_motion(self, bbox_current, bbox_prev):
        """Compute motion vector from bbox displacement"""
        # Current and previous bbox centers
        cx_curr = (bbox_current[0] + bbox_current[2]) / 2
        cy_curr = (bbox_current[1] + bbox_current[3]) / 2
        cx_prev = (bbox_prev[0] + bbox_prev[2]) / 2
        cy_prev = (bbox_prev[1] + bbox_prev[3]) / 2
        
        # Velocity
        vx = cx_curr - cx_prev
        vy = cy_curr - cy_prev
        speed = np.sqrt(vx**2 + vy**2)
        
        # Direction (angle in degrees)
        direction = np.degrees(np.arctan2(vy, vx)) % 360
        
        return np.array([vx, vy, speed, direction])


class CameraTracker:
    """Enhanced camera tracker with motion tracking"""
    def __init__(self, camera_id, video_source, shared_gallery, reid_model, display_frame_queue=None):
        self.camera_id = camera_id
        self.video_source = video_source
        self.shared_gallery = shared_gallery
        self.reid = reid_model
        self.display_queue = display_frame_queue
        
        print(f"Camera {camera_id}: Loading YOLO detector...")
        self.detector = YOLO('yolov8n.pt')
        self.vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck
        
        # Tracking data
        self.local_to_global = {}
        self.last_feature_extraction = {}
        self.track_history = defaultdict(lambda: deque(maxlen=10))  # Store bbox history
        
        self.cap = None
        self.running = False
        
    def get_vehicle_crop(self, frame, bbox):
        """Extract vehicle crop from frame"""
        x1, y1, x2, y2 = map(int, bbox)
        h, w = frame.shape[:2]
        
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        
        if x2 <= x1 or y2 <= y1:
            return None
        
        return frame[y1:y2, x1:x2]
    
    def draw_info(self, frame, bbox, global_id, local_id, class_name, is_multi_camera):
        """Draw bounding box and information"""
        x1, y1, x2, y2 = map(int, bbox)
        
        color = (0, 0, 255) if is_multi_camera else (0, 255, 0)
        
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        label = f"G-ID:{global_id}" 
        # G-ID:{global_id} L-ID:{local_id} {class_name}
        if is_multi_camera:
            label += " [MULTI-CAM]"
        
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
        cv2.rectangle(frame, (x1, y1 - text_h - 10), (x1 + text_w, y1), color, -1)
        cv2.putText(frame, label, (x1, y1 - 5), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
        
        return frame
    
    def process_camera(self):
        """Main processing loop"""
        self.cap = cv2.VideoCapture(self.video_source)
        
        if not self.cap.isOpened():
            print(f"Camera {self.camera_id}: Cannot open video source")
            return
        
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        
        print(f"Camera {self.camera_id}: Started ({width}x{height} @ {fps}fps)")
        
        frame_count = 0
        self.running = True
        
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    break
                
                frame_count += 1
                start_time = time.time()
                
                # Run detection and tracking
                results = self.detector.track(
                    frame,
                    persist=True,
                    classes=self.vehicle_classes,
                    verbose=False,
                    conf=0.3
                )
                
                # Process detections
                if results[0].boxes is not None and results[0].boxes.id is not None:
                    boxes = results[0].boxes.xyxy.cpu().numpy()
                    track_ids = results[0].boxes.id.cpu().numpy().astype(int)
                    classes = results[0].boxes.cls.cpu().numpy().astype(int)
                    
                    for bbox, local_id, cls in zip(boxes, track_ids, classes):
                        class_name = results[0].names[cls]
                        
                        # Get previous bbox for motion computation
                        prev_bbox = None
                        if len(self.track_history[local_id]) > 0:
                            prev_bbox = self.track_history[local_id][-1]
                        
                        # Store current bbox
                        self.track_history[local_id].append(bbox)
                        
                        # Extract features periodically or for new tracks
                        should_extract = (
                            local_id not in self.local_to_global or
                            frame_count - self.last_feature_extraction.get(local_id, 0) > 20  # More frequent
                        )
                        
                        global_id = self.local_to_global.get(local_id)
                        is_multi_camera = False
                        
                        if should_extract:
                            crop = self.get_vehicle_crop(frame, bbox)
                            
                            if crop is not None:
                                features_dict = self.reid.extract_all_features(crop, bbox, prev_bbox)
                                
                                if features_dict is not None:
                                    # Match or add to shared gallery
                                    global_id, is_reidentified = self.shared_gallery.add_or_match(
                                        features_dict, self.camera_id, local_id, frame_count, bbox
                                    )
                                    
                                    self.local_to_global[local_id] = global_id
                                    self.last_feature_extraction[local_id] = frame_count
                                    
                                    # Check if seen in multiple cameras
                                    vehicle_data = self.shared_gallery.gallery.get(global_id)
                                    if vehicle_data:
                                        is_multi_camera = len(vehicle_data['cameras_seen']) > 1
                        
                        # Draw information
                        if global_id is not None:
                            vehicle_data = self.shared_gallery.gallery.get(global_id)
                            if vehicle_data:
                                is_multi_camera = len(vehicle_data['cameras_seen']) > 1
                            
                            frame = self.draw_info(frame, bbox, global_id, local_id, 
                                                 class_name, is_multi_camera)
                
                # Add stats
                stats = self.shared_gallery.get_statistics()
                fps_current = 1.0 / (time.time() - start_time)
                
                cv2.putText(frame, f"Camera {self.camera_id}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                cv2.putText(frame, f"FPS: {fps_current:.1f}", (10, 60),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Total Vehicles: {stats['total_vehicles']}", (10, 90),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
                cv2.putText(frame, f"Multi-Cam: {stats['multi_camera_vehicles']}", (10, 120),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
                
                # Send to display
                if self.display_queue is not None:
                    try:
                        self.display_queue.put((self.camera_id, frame.copy()), block=False)
                    except:
                        pass
                
                if frame_count % 30 == 0:
                    print(f"Camera {self.camera_id}: Frame {frame_count} | FPS: {fps_current:.1f}")
                    
        except Exception as e:
            print(f"Camera {self.camera_id} error: {e}")
        finally:
            self.cleanup()
    
    def stop(self):
        self.running = False
    
    def cleanup(self):
        if self.cap:
            self.cap.release()
        print(f"Camera {self.camera_id}: Stopped")


class MultiCameraSystem:
    """Multi-camera system with enhanced re-identification"""
    def __init__(self, camera_configs, reid_threshold=0.55):
        self.camera_configs = camera_configs
        self.shared_gallery = SharedVehicleGallery(
            reid_threshold=reid_threshold,
            same_camera_threshold=0.75
        )
        
        print("Initializing enhanced Re-ID model...")
        self.reid = EnhancedVehicleReID(device='cpu')
        
        self.display_queue = Queue(maxsize=len(camera_configs) * 2)
        self.camera_trackers = []
        self.threads = []
        
    def start(self):
        print(f"\nStarting {len(self.camera_configs)} cameras...\n")
        
        for config in self.camera_configs:
            tracker = CameraTracker(
                camera_id=config['id'],
                video_source=config['source'],
                shared_gallery=self.shared_gallery,
                reid_model=self.reid,
                display_frame_queue=self.display_queue
            )
            
            self.camera_trackers.append(tracker)
            
            thread = threading.Thread(target=tracker.process_camera)
            thread.daemon = True
            thread.start()
            self.threads.append(thread)
            
            time.sleep(1)
        
        self.display_frames()
    
    def display_frames(self):
        """Display frames from all cameras"""
        print("\nPress 'q' to quit\n")
        
        camera_frames = {}
        MAX_WINDOW_WIDTH = 1280
        MAX_WINDOW_HEIGHT = 720
        
        try:
            while True:
                while not self.display_queue.empty():
                    camera_id, frame = self.display_queue.get()
                    camera_frames[camera_id] = frame
                
                if camera_frames:
                    num_cams = len(camera_frames)
                    target_height = MAX_WINDOW_HEIGHT // 2 if num_cams > 2 else MAX_WINDOW_HEIGHT
                    
                    resized_frames = []
                    for cam_id in sorted(camera_frames.keys()):
                        frame = camera_frames[cam_id]
                        h, w = frame.shape[:2]
                        scale = target_height / h
                        new_w = int(w * scale)
                        resized = cv2.resize(frame, (new_w, target_height))
                        resized_frames.append(resized)
                    
                    # Arrange frames
                    if num_cams == 1:
                        combined = resized_frames[0]
                    elif num_cams == 2:
                        combined = np.hstack(resized_frames)
                    else:
                        while len(resized_frames) % 2 != 0:
                            blank = np.zeros_like(resized_frames[0])
                            resized_frames.append(blank)
                        
                        rows = []
                        for i in range(0, len(resized_frames), 2):
                            row = np.hstack(resized_frames[i:i+2])
                            rows.append(row)
                        combined = np.vstack(rows)
                    
                    # Final resize if needed
                    h, w = combined.shape[:2]
                    if w > MAX_WINDOW_WIDTH or h > MAX_WINDOW_HEIGHT:
                        scale = min(MAX_WINDOW_WIDTH / w, MAX_WINDOW_HEIGHT / h)
                        combined = cv2.resize(combined, (int(w * scale), int(h * scale)))
                    
                    cv2.imshow('Enhanced Multi-Camera Vehicle Tracking', combined)
                
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                    
        except KeyboardInterrupt:
            print("\nInterrupted. Stopping...")
        finally:
            self.stop()
    
    def stop(self):
        for tracker in self.camera_trackers:
            tracker.stop()
        
        for thread in self.threads:
            thread.join(timeout=2)
        
        cv2.destroyAllWindows()
        
        stats = self.shared_gallery.get_statistics()
        print(f"\n{'='*60}")
        print(f"Multi-Camera Tracking Complete!")
        print(f"Total unique vehicles: {stats['total_vehicles']}")
        print(f"Vehicles seen in multiple cameras: {stats['multi_camera_vehicles']}")
        print(f"{'='*60}\n")



print("Initializing Multi-Camera Vehicle Tracking System...")

camera_configs = [
    {'id': 'CAM1', 'source': 'VIRAT_S_000203_05_001122_001159.mp4'},
    {'id': 'CAM2', 'source': 'VIRAT_S_000203_05_001122_001159.mp4'},
    {'id': 'CAM3', 'source': 'VIRAT_S_000206_07_001501_001600.mp4'},
    {'id': 'CAM4', 'source': 'VIRAT_S_000203_09_001789_001842.mp4'},
]

system = MultiCameraSystem(
    camera_configs=camera_configs,
    reid_threshold=0.55
)

system.start()
