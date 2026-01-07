# PaddleOCR Heading/Title Mini Project

Mini project: chạy OCR tiếng Việt bằng PaddleOCR trên 1 trang PDF và tự động chọn dòng tiêu đề dựa trên `heading` và `title`.
Đầu ra gồm ảnh debug và JSON kết quả.

## Environment
- macOS, Python 3.11 (venv)
- PaddlePaddle CPU

## Install
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -U pip

python -m pip install paddlepaddle -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
python -m pip install -r requirements.txt
