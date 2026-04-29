
import sys
import joblib
import torch
import torch.nn.functional as F
from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
    QTextEdit, QPushButton, QLabel, QProgressBar, QGroupBox
)
from PyQt6.QtCore import Qt, QTimer
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification

MAX_CHARS = 2000
class AIDetectorApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Human vs AI Article Detector")
        self.setMinimumSize(900, 600)
        self.init_ui()
        QTimer.singleShot(0, self.init_models)

    def init_models(self):
        self.logreg = joblib.load("Models/model_tfidf_logreg.pkl")
        self.svm = joblib.load("Models/model_tfidf_svm.pkl")
        self.tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")
        self.bert = DistilBertForSequenceClassification.from_pretrained("Models/model_distilbert")
        self.bert.eval()

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.bert.to(self.device)

    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)

        main_layout.addWidget(QLabel("Makale Metni:"))

        self.text_input = QTextEdit()
        self.text_input.setPlaceholderText("Analiz edilecek makaleyi buraya yapıştırın...")
        self.text_input.textChanged.connect(self.on_text_changed)
        main_layout.addWidget(self.text_input)

        self.char_label = QLabel(f"0 / {MAX_CHARS}")
        self.char_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        self.char_label.setStyleSheet("color: #666; font-size: 11px;")
        main_layout.addWidget(self.char_label)

        self.analyze_btn = QPushButton("Analiz Et")
        self.analyze_btn.setEnabled(False)
        self.analyze_btn.setStyleSheet("""
            QPushButton {
                background-color: #4CAF50;
                color: white;
                font-weight: bold;
                padding: 10px;
                border-radius: 6px;
            }
            QPushButton:disabled {
                background-color: #9E9E9E;
                color: #E0E0E0;
            }
        """)
        self.analyze_btn.clicked.connect(self.run_analysis)
        main_layout.addWidget(self.analyze_btn)

        results_layout = QHBoxLayout()

        self.lr_ui = self.create_model_box("Logistic Regression")
        self.svm_ui = self.create_model_box("SVM")
        self.bert_ui = self.create_model_box("DistilBERT")

        results_layout.addWidget(self.lr_ui["group"])
        results_layout.addWidget(self.svm_ui["group"])
        results_layout.addWidget(self.bert_ui["group"])

        main_layout.addLayout(results_layout)

    def create_model_box(self, title):
        group = QGroupBox(title)
        layout = QVBoxLayout()

        ai_label = QLabel("AI Olasılığı: %0")
        ai_bar = QProgressBar()
        ai_bar.setStyleSheet("QProgressBar::chunk { background-color: #FF5252; }")

        human_label = QLabel("İnsan Olasılığı: %0")
        human_bar = QProgressBar()
        human_bar.setStyleSheet("QProgressBar::chunk { background-color: #2196F3; }")

        layout.addWidget(ai_label)
        layout.addWidget(ai_bar)
        layout.addWidget(human_label)
        layout.addWidget(human_bar)
        group.setLayout(layout)

        return {"group": group, "ai_l": ai_label, "ai_b": ai_bar, "hu_l": human_label, "hu_b": human_bar}

    def on_text_changed(self):
        text = self.text_input.toPlainText()

        if len(text) > MAX_CHARS:
            cursor = self.text_input.textCursor()
            pos = cursor.position()
            self.text_input.blockSignals(True)
            self.text_input.setPlainText(text[:MAX_CHARS])
            cursor.setPosition(min(pos, MAX_CHARS))
            self.text_input.setTextCursor(cursor)
            self.text_input.blockSignals(False)
            text = self.text_input.toPlainText()

        self.char_label.setText(f"{len(text)} / {MAX_CHARS}")
        self.analyze_btn.setEnabled(len(text.strip()) > 0)

    def run_analysis(self):
        text = self.text_input.toPlainText().strip()
        if not text:
            return

        p_lr = self.logreg.predict_proba([text])[0]
        self.update_ui_element(self.lr_ui, p_lr[0] * 100, p_lr[1] * 100)

        p_svm = self.svm.predict_proba([text])[0]
        self.update_ui_element(self.svm_ui, p_svm[0] * 100, p_svm[1] * 100)

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=256
        ).to(self.device)

        with torch.no_grad():
            out = self.bert(**inputs)
            p_bert = F.softmax(out.logits, dim=1)[0].cpu().numpy()

        self.update_ui_element(self.bert_ui, p_bert[0] * 100, p_bert[1] * 100)

    def update_ui_element(self, ui, ai_val, hu_val):
        ui["ai_l"].setText(f"AI Olasılığı: %{ai_val:.2f}")
        ui["ai_b"].setValue(int(ai_val))
        ui["hu_l"].setText(f"İnsan Olasılığı: %{hu_val:.2f}")
        ui["hu_b"].setValue(int(hu_val))


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = AIDetectorApp()
    window.show()
    sys.exit(app.exec())