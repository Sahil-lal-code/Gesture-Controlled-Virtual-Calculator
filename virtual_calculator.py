import cv2
import mediapipe as mp
import numpy as np
import time
import math

class VirtualButton:
    def __init__(self, pos, text, size=(80, 80), color=(180, 180, 180), active_color=(0, 255, 0)):
        self.pos = pos
        self.size = size
        self.text = text
        self.color = color
        self.active_color = active_color
        self.active = False
        self.last_activation = 0

class VirtualCalculator:
    def __init__(self):
        # Initialize hand tracking with higher confidence
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.9,
            min_tracking_confidence=0.9
        )
        
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        
        # Calculator state
        self.expression = ""
        self.last_press_time = 0
        self.debounce_time = 0.5
        self.pinch_threshold = 25
        self.pinch_active = False
        self.last_pinch_state = False
        
        # Button layout
        self.buttons = [
            ['7', '8', '9', '/'],
            ['4', '5', '6', '*'],
            ['1', '2', '3', '-'],
            ['C', '0', '=', '+']
        ]
        self.button_size = 80
        self.button_margin = 20
        self.calc_x = 800
        self.calc_y = 100
        
        # Create button objects
        self.button_list = []
        for y, row in enumerate(self.buttons):
            for x, text in enumerate(row):
                bx = self.calc_x + x * (self.button_size + self.button_margin)
                by = self.calc_y + y * (self.button_size + self.button_margin)
                color = self.get_button_color(text)
                self.button_list.append(VirtualButton((bx, by), text, color=color))
    
    def get_button_color(self, text):
        color_map = {
            'C': (255, 100, 100),
            '=': (100, 100, 255),
            '/': (100, 200, 100),
            '*': (100, 200, 100),
            '-': (100, 200, 100),
            '+': (100, 200, 100)
        }
        return color_map.get(text, (180, 180, 180))
    
    def draw_calculator(self, frame):
        # Draw calculator background
        calc_width = 4 * (self.button_size + self.button_margin)
        calc_height = 4 * (self.button_size + self.button_margin)
        cv2.rectangle(frame, 
                     (self.calc_x, self.calc_y),
                     (self.calc_x + calc_width, self.calc_y + calc_height),
                     (240, 240, 240), -1)
        
        # Draw display
        cv2.rectangle(frame,
                     (self.calc_x, self.calc_y - 70),
                     (self.calc_x + calc_width, self.calc_y - 10),
                     (255, 255, 255), -1)
        cv2.putText(frame, self.expression, 
                   (self.calc_x + 10, self.calc_y - 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        # Draw buttons
        for button in self.button_list:
            x, y = button.pos
            w, h = button.size
            
            color = button.active_color if button.active else button.color
            cv2.rectangle(frame, (x, y), (x + w, y + h), color, -1)
            cv2.rectangle(frame, (x, y), (x + w, y + h), (100, 100, 100), 2)
            
            text_size = cv2.getTextSize(button.text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
            text_x = x + (w - text_size[0]) // 2
            text_y = y + (h + text_size[1]) // 2
            cv2.putText(frame, button.text, (text_x, text_y),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
        
        return frame
    
    def detect_pinch(self, frame, landmarks):
        # Get thumb (4) and index (8) tips
        thumb = landmarks.landmark[4]
        index = landmarks.landmark[8]
        
        h, w = frame.shape[:2]
        thumb_x, thumb_y = int(thumb.x * w), int(thumb.y * h)
        index_x, index_y = int(index.x * w), int(index.y * h)
        
        # Calculate distance
        distance = math.hypot(thumb_x - index_x, thumb_y - index_y)
        
        # Visual feedback
        cv2.line(frame, (thumb_x, thumb_y), (index_x, index_y), 
                (0, 255, 0) if distance < self.pinch_threshold else (0, 0, 255), 3)
        cv2.circle(frame, (thumb_x, thumb_y), 8, (0, 0, 255), -1)
        cv2.circle(frame, (index_x, index_y), 8, (0, 0, 255), -1)
        
        current_pinch = distance < self.pinch_threshold
        
        # Detect pinch state change (from not pinching to pinching)
        if current_pinch and not self.last_pinch_state:
            midpoint_x = (thumb_x + index_x) // 2
            midpoint_y = (thumb_y + index_y) // 2
            cv2.circle(frame, (midpoint_x, midpoint_y), 10, (0, 255, 0), -1)
            self.last_pinch_state = True
            return (midpoint_x, midpoint_y)
        
        self.last_pinch_state = current_pinch
        return None
    
    def check_button_press(self, frame, pinch_pos):
        current_time = time.time()
        if current_time - self.last_press_time < self.debounce_time:
            return
        
        px, py = pinch_pos
        
        for button in self.button_list:
            x, y = button.pos
            w, h = button.size
            
            if x <= px <= x + w and y <= py <= y + h:
                button.active = True
                button.last_activation = current_time
                self.last_press_time = current_time
                
                # Immediate visual feedback
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), -1)
                text_size = cv2.getTextSize(button.text, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)[0]
                text_x = x + (w - text_size[0]) // 2
                text_y = y + (h + text_size[1]) // 2
                cv2.putText(frame, button.text, (text_x, text_y),
                           cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
                cv2.imshow("Gesture Calculator", frame)
                cv2.waitKey(50)  # Show feedback briefly
                
                # Handle button press
                if button.text == 'C':
                    self.expression = ""
                elif button.text == '=':
                    try:
                        self.expression = str(eval(self.expression))
                    except:
                        self.expression = "Error"
                elif button.text == '⌫':
                    self.expression = self.expression[:-1]
                else:
                    self.expression += button.text
                
                return
    
    def run(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                continue
                
            frame = cv2.flip(frame, 1)
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            
            # Process hands
            results = self.hands.process(frame_rgb)
            
            # Draw calculator
            frame = self.draw_calculator(frame)
            
            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    # Draw hand landmarks
                    mp.solutions.drawing_utils.draw_landmarks(
                        frame, hand_landmarks, 
                        self.mp_hands.HAND_CONNECTIONS,
                        mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                        mp.solutions.drawing_styles.get_default_hand_connections_style())
                    
                    # Detect pinch
                    pinch_pos = self.detect_pinch(frame, hand_landmarks)
                    if pinch_pos:
                        self.check_button_press(frame, pinch_pos)
            
            # Update button states
            current_time = time.time()
            for button in self.button_list:
                if button.active and current_time - button.last_activation > 0.1:
                    button.active = False
            
            # Show instructions
            cv2.putText(frame, "Pinch to press buttons (one pinch per press)", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            cv2.putText(frame, "Press Q to quit", (50, 100),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            
            cv2.imshow("Gesture Calculator", frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
                
        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    calculator = VirtualCalculator()
    calculator.run()
