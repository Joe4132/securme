import sys
import os
import ctypes

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    from PyQt6.QtWidgets import QApplication
    from PyQt6.QtCore import Qt
    from gui import SecurityCameraGUI
except ImportError as e:
    print(f"Error importing dependencies: {e}")
    print("\nPlease install required packages:")
    print("  pip install -r requirements.txt")
    print("\nAlso install Ollama from: https://ollama.ai")
    print("Then pull a vision model: ollama pull llava")
    sys.exit(1)


def main():
    if sys.platform == 'win32':
        try:
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
                "securitycamera.ai.app"
            )
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName("AI Security Camera System")
    app.setOrganizationName("SecurityAI")

    app.setStyle('Fusion')

    window = SecurityCameraGUI()
    window.show()

    sys.exit(app.exec())


if __name__ == '__main__':
    main()
