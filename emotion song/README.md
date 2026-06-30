# Moodframe - Emotion Music AI

Moodframe is a web-based artificial intelligence application that scans your facial expression in real-time and instantly plays a song that matches your current emotion. "What's on your face, becomes a song."

## Features
- **Real-time Emotion Detection**: Uses advanced computer vision (`DeepFace` and `OpenCV`) to analyze your facial expressions live from your webcam.
- **Dynamic UI**: Features a beautiful glassmorphism interface that dynamically reacts with pulsing borders and color changes corresponding to your detected emotion.
- **Local Audio Playback**: Instantly plays high-quality `.m4a` music tracks corresponding to 8 different emotional states (Happy, Sad, Angry, Fear, Surprise, Disgust, Neutral, Contempt).
- **Pause & Resume**: Easily pause the camera scanning to save CPU resources while enjoying the music.

## Technologies Used
- **Backend**: Python, Flask, OpenCV (cv2)
- **AI/ML**: DeepFace (Facial Recognition & Emotion Detection)
- **Frontend**: HTML5, Vanilla CSS (Glassmorphism), JavaScript
- **Media**: yt-dlp (for downloading high-quality audio streams)

## Prerequisites
Ensure you have the following installed on your system:
- Python 3.8 or higher
- A working webcam

## Installation

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/moodframe.git
   cd moodframe
   ```

2. **Set up a virtual environment (Optional but recommended):**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # Mac/Linux
   source .venv/bin/activate
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
   *(Ensure your `requirements.txt` includes: `flask`, `opencv-python`, `deepface`, `tf-keras`)*

## How to Run

1. Start the Flask server:
   ```bash
   python app.py
   ```
2. Open your web browser and navigate to:
   ```
   http://127.0.0.1:5001
   ```
3. Click **"Start Experience"**, allow camera permissions if prompted, and let the AI scan your face!

## Troubleshooting

- **Camera Error (Cannot read webcam):** 
  If you see a black screen or an error message about the webcam, ensure that:
  - No other application (Zoom, Teams, OBS) is currently using the camera.
  - Your Windows/Mac Privacy Settings explicitly allow desktop apps and Python to access the camera.
- **Instant Locking on Refresh:**
  If the browser caches old data, try performing a Hard Refresh (`Ctrl` + `F5` on Windows, or `Cmd` + `Shift` + `R` on Mac).

## License
MIT License
