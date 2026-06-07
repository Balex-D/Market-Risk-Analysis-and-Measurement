import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import skew, kurtosis

# 1. ĐỌC DỮ LIỆU
# Giả sử file đã được lưu cục bộ
df_single = pd.read_csv("data/Topic_4_VaR.csv")
df_portfolio = pd.read_csv("data/Topic_4_VaR_portfolio.csv")

# Gộp dữ liệu
df_all = pd.concat([df_single, df_portfolio])

# 2. XỬ LÝ DỮ LIỆU SẠCH
# Chuyển định dạng ngày tháng
df_all['time'] = pd.to_datetime(df_all['time'])

# Loại bỏ các dòng trùng lặp (dữ liệu nguồn có một số ngày bị lặp)
df_all = df_all.drop_duplicates(subset=['time', 'symbol'])

# Pivot dữ liệu để đưa các mã chứng khoán thành các cột giá đóng cửa
price_df = df_all.pivot(index='time', columns='symbol', values='close')

# Xử lý giá trị thiếu (nếu có) bằng phương pháp điền ngược/xuôi
price_df = price_df.ffill()

# 3. TÍNH TOÁN TỶ SUẤT SINH LỢI LOGARIT (LOG RETURNS)
returns_df = np.log(price_df / price_df.shift(1)).dropna()

# 4. THỐNG KÊ MÔ TẢ
desc_stats = returns_df.describe().T
desc_stats['skewness'] = returns_df.apply(skew)
desc_stats['kurtosis'] = returns_df.apply(kurtosis)

print("--- BẢNG THỐNG KÊ MÔ TẢ TỶ SUẤT SINH LỢI ---")
print(desc_stats[['mean', 'std', 'min', 'max', 'skewness', 'kurtosis']])

# 5. TRỰC QUAN HÓA
plt.figure(figsize=(15, 10))

# Biểu đồ chuỗi giá
plt.subplot(2, 2, 1)
for col in price_df.columns:
    plt.plot(price_df.index, price_df[col], label=col)
plt.title('Biến động giá đóng cửa (2022 - 2025)')
plt.legend()

# Biểu đồ chuỗi Returns
plt.subplot(2, 2, 2)
plt.plot(returns_df.index, returns_df['TCB'], color='red', alpha=0.5)
plt.title('Biến động Returns hàng ngày (Ví dụ mã TCB)')

# Histogram phân phối Returns
plt.subplot(2, 2, 3)
sns.histplot(returns_df['TCB'], kde=True, color='purple')
plt.title('Phân phối tỷ suất sinh lợi TCB')

# Ma trận tương quan (Rất quan trọng trong quản trị rủi ro danh mục)
plt.subplot(2, 2, 4)
sns.heatmap(returns_df.corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Ma trận tương quan giữa các tài sản')

plt.tight_layout()
plt.show()

# Xuất dữ liệu sạch sẵn sàng cho mô hình rủi ro
# returns_df.to_csv('cleaned_returns.csv')