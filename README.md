# MLOps Classification Project

Dự án MLOps hoàn chỉnh sử dụng MLflow cho việc theo dõi thí nghiệm, đăng ký mô hình và triển khai ứng dụng web Flask.

## 🎯 Mục tiêu dự án

1. **Tạo dữ liệu phân loại** sử dụng `sklearn.datasets.make_classification`
2. **Xây dựng mô hình học máy** đơn giản cho bài toán phân loại
3. **Tối ưu siêu tham số** với nhiều phương pháp khác nhau
4. **So sánh và đánh giá** các mô hình
5. **Đăng ký mô hình tốt nhất** vào MLflow Model Registry
6. **Triển khai ứng dụng web Flask** sử dụng mô hình tốt nhất

## 🏗️ Cấu trúc dự án

```
DevOp/
├── data_generator.py          # Tạo dữ liệu phân loại
├── train_model.py            # Huấn luyện mô hình cơ bản
├── hyperparameter_tuning.py  # Tối ưu siêu tham số
├── model_registry.py         # Quản lý và đăng ký mô hình
├── app.py                    # Ứng dụng web Flask
├── run_pipeline.py           # Script chạy toàn bộ pipeline
├── requirements.txt          # Dependencies
├── templates/
│   └── index.html           # Template web interface
├── plots/                   # Confusion matrices
├── data/                    # Generated datasets
└── mlruns/                  # MLflow tracking data
```

## 🛠️ Cài đặt

### 1. Clone repository và cài đặt dependencies

```bash
# Di chuyển đến thư mục dự án
cd DevOp

# Cài đặt dependencies
pip install -r requirements.txt
```

### 2. Dependencies chính

- **MLflow**: Theo dõi thí nghiệm và quản lý mô hình
- **Scikit-learn**: Machine learning algorithms
- **Flask**: Web framework
- **Pandas/Numpy**: Data manipulation
- **Matplotlib/Seaborn**: Visualization
- **Hyperopt**: Bayesian optimization

## 🚀 Cách sử dụng

### Phương pháp 1: Chạy toàn bộ pipeline (Khuyến nghị)

```bash
python run_pipeline.py
```

Pipeline sẽ tự động:
1. ✅ Kiểm tra dependencies
2. 📊 Tạo dữ liệu phân loại
3. 🤖 Huấn luyện mô hình cơ bản
4. ⚙️ Tối ưu siêu tham số
5. 🏆 Đăng ký mô hình tốt nhất
6. 🌐 Khởi động ứng dụng web

### Phương pháp 2: Chạy từng bước

#### Bước 1: Tạo dữ liệu
```bash
python data_generator.py
```

#### Bước 2: Huấn luyện mô hình cơ bản
```bash
python train_model.py
```

#### Bước 3: Tối ưu siêu tham số
```bash
python hyperparameter_tuning.py
```

#### Bước 4: Đăng ký mô hình tốt nhất
```bash
python model_registry.py
```

#### Bước 5: Khởi động ứng dụng web
```bash
python app.py
```

## 📊 Tính năng chính

### 1. Tạo dữ liệu linh hoạt
- Nhiều cấu hình dataset khác nhau
- Tùy chỉnh số lượng mẫu, features, và độ phức tạp
- Lưu trữ dữ liệu dạng CSV

### 2. Huấn luyện mô hình đa dạng
- **Logistic Regression**: Mô hình tuyến tính
- **Random Forest**: Ensemble learning
- **SVM**: Support Vector Machine

### 3. Tối ưu siêu tham số tiên tiến
- **Grid Search**: Tìm kiếm toàn diện
- **Random Search**: Tìm kiếm ngẫu nhiên
- **Bayesian Optimization**: Tìm kiếm thông minh với Hyperopt

### 4. MLflow Integration
- Theo dõi tất cả thí nghiệm
- Lưu trữ metrics, parameters, artifacts
- Model Registry với versioning
- Staging và Production deployment

### 5. Web Application
- **Modern UI**: Bootstrap 5 với thiết kế responsive
- **Real-time Prediction**: API endpoints cho prediction
- **Model Information**: Hiển thị thông tin mô hình production
- **Sample Data**: Tạo dữ liệu mẫu để test
- **API Documentation**: Hướng dẫn sử dụng API

## 🔍 Chi tiết kỹ thuật

### Metrics đánh giá
- **Accuracy**: Độ chính xác tổng thể
- **Precision**: Độ chính xác theo class
- **Recall**: Độ nhậy theo class  
- **F1-Score**: Điểm số cân bằng (tiêu chí chính)

### Hyperparameter Tuning

#### Random Forest
- `n_estimators`: [50, 100, 200]
- `max_depth`: [3, 5, 7, 10, None]
- `min_samples_split`: [2, 5, 10]
- `min_samples_leaf`: [1, 2, 4]
- `max_features`: ['sqrt', 'log2', None]

#### Logistic Regression
- `C`: [0.001, 0.01, 0.1, 1, 10, 100]
- `penalty`: ['l1', 'l2']
- `solver`: ['liblinear', 'saga']
- `max_iter`: [100, 500, 1000, 2000]

#### SVM (với Bayesian Optimization)
- `C`: log-uniform(0.01, 100)
- `gamma`: log-uniform(0.001, 1)
- `kernel`: ['rbf', 'poly', 'sigmoid']

## 🌐 Web Application API

### Endpoints

#### GET /
- **Mô tả**: Trang chủ với form prediction
- **Response**: HTML page

#### POST /predict
- **Mô tả**: API prediction với JSON
- **Input**: `{"features": [1.2, -0.5, 2.1, ...]}`
- **Output**: `{"prediction": 1, "prediction_proba": [0.3, 0.7]}`

#### GET /model_info
- **Mô tả**: Thông tin mô hình production
- **Output**: Model metadata

#### GET /generate_sample
- **Mô tả**: Tạo dữ liệu mẫu để test
- **Output**: `{"features": [...], "feature_count": 20}`

#### GET /health
- **Mô tả**: Health check
- **Output**: `{"status": "healthy", "model_loaded": true}`

### Ví dụ sử dụng API

```bash
# Test với curl
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [1.2, -0.5, 2.1, 0.8, -1.1, 3.2, 0.1, -0.7, 1.9, 0.3, -1.5, 2.8, 0.9, -0.2, 1.7, -1.3, 0.6, 2.4, -0.8, 1.1]}'

# Kiểm tra health
curl http://localhost:5000/health

# Lấy thông tin mô hình
curl http://localhost:5000/model_info
```

## 📈 Kết quả và Monitoring

### MLflow UI
Truy cập `http://localhost:5001` để xem:
- **Experiments**: Tất cả thí nghiệm và runs
- **Models**: Model Registry với versions
- **Metrics**: Biểu đồ performance
- **Artifacts**: Confusion matrices, model files

### Files được tạo
- `model_comparison.csv`: So sánh mô hình cơ bản
- `tuning_results_*.csv`: Kết quả tuning theo dataset
- `all_models_comparison.csv`: So sánh tất cả mô hình
- `production_model_info.json`: Thông tin mô hình production
- `plots/confusion_matrix_*.png`: Confusion matrices

## 🔧 Customization

### Thay đổi cấu hình dữ liệu
Chỉnh sửa trong `data_generator.py`:
```python
datasets = [
    {"n_samples": 2000, "n_features": 25, "n_informative": 15, "name": "custom"},
    # Thêm cấu hình mới...
]
```

### Thêm mô hình mới
Trong `train_model.py`:
```python
from sklearn.ensemble import GradientBoostingClassifier

models = {
    'Gradient Boosting': GradientBoostingClassifier(random_state=42),
    # Existing models...
}
```

### Tùy chỉnh hyperparameters
Chỉnh sửa parameter grids trong `hyperparameter_tuning.py`

## 🐛 Troubleshooting

### Lỗi thường gặp

1. **ModuleNotFoundError**: 
   ```bash
   pip install -r requirements.txt
   ```

2. **MLflow UI không khởi động**:
   ```bash
   mlflow ui --port 5001 --host 0.0.0.0
   ```

3. **Port already in use**:
   - Thay đổi port trong `app.py`: `app.run(port=5002)`
   - Hoặc kill process: `lsof -ti:5000 | xargs kill -9`

4. **Model not found**:
   - Chạy lại pipeline: `python run_pipeline.py`
   - Kiểm tra MLflow tracking: `ls mlruns/`

### Performance tuning
- Giảm số lượng hyperparameter combinations
- Sử dụng dataset nhỏ hơn cho testing
- Tăng `n_jobs=-1` cho parallel processing

## 📝 Kết luận

Dự án này demonstrate một MLOps pipeline hoàn chỉnh bao gồm:

✅ **Data Generation**: Tạo dữ liệu synthetic linh hoạt  
✅ **Model Training**: Nhiều algorithms với MLflow tracking  
✅ **Hyperparameter Tuning**: Grid search, Random search, Bayesian optimization  
✅ **Model Comparison**: Systematic evaluation và selection  
✅ **Model Registry**: Versioning và staging với MLflow  
✅ **Web Deployment**: Flask app với modern UI  
✅ **API Integration**: RESTful endpoints cho production use  

Pipeline này có thể được mở rộng và adapt cho các bài toán machine learning khác trong thực tế.

## 🤝 Contribution

Để contribute vào dự án:
1. Fork repository
2. Tạo feature branch: `git checkout -b feature-name`
3. Commit changes: `git commit -m 'Add feature'`
4. Push to branch: `git push origin feature-name`
5. Tạo Pull Request

---

**Tác giả**: MLOps Team  
**Ngày**: 2024  
**Framework**: MLflow + Flask + Scikit-learn 