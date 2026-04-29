# HumanOrAI

Bu proje, verilen bir makale metninin insan mı yoksa yapay zekâ tarafından mı yazıldığını tahmin etmek için geliştirilmiş masaüstü bir uygulamadır. Aynı metin üzerinde birden fazla makine öğrenmesi modelini paralel olarak çalıştırır ve sonuçları karşılaştırmalı şekilde gösterir.

## Kullanılan Modeller

Uygulama üç farklı yaklaşımı aynı anda çalıştırır:

- **Logistic Regression**
- **Support Vector Machine (SVM)**
- **Fine-tuned DistilBERT**


## Arayüz

<img width="894" height="627" alt="Arayuz" src="https://github.com/user-attachments/assets/499240c7-776a-4b49-95d1-16b51828dff3" />


## Gereksinimler

- Python 3.9+

## Kurulum

```bash
git clone https://github.com/adnankuran0/HumanOrAI.git
cd HumanOrAI
python -m venv venv
source venv/bin/activate      # Linux / macOS
venv\Scripts\activate         # Windows
pip install -r requirements.txt
