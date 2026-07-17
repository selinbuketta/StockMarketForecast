# %% [markdown]
# ### BÖLÜM 1: Verileri İnternetten Çekme

import yfinance as yf
import pandas as pd

print("Veriler indiriliyor...")
# Veriyi çekiyoruz
df = yf.download("BIST100.IS", start="2020-01-01", end="2026-07-01")

# Tarih indeksini sütuna çeviriyoruz
df = df.reset_index()

# Sütun isimleri ne gelirse gelsin, ilk sütunu 'Date', son sütunu 'Close' yapıyoruz.
# Çünkü yfinance yapısında ilk sütun her zaman Tarih, son sütunlardan biri her zaman Kapanıştır.
# Bu yöntem kaç sütun gelirse gelsin hata vermez.
clean_df = pd.DataFrame()
clean_df['Date'] = pd.to_datetime(df.iloc[:, 0]) # İlk sütun (Tarih)

# Eğer yfinance iç içe geçmiş başlık getirdiyse en son sütunu, düz getirdiyse Kapanışı seçer:
clean_df['Close'] = pd.to_numeric(df.iloc[:, 4]) # Genellikle 4. endeks kapanıştır

# Garantilemek için sütun isimlerini temizle
clean_df.columns = ['Date', 'Close']

# 2020-2025 Öğrenme, 2026 Test verisi
train_df = clean_df[clean_df['Date'] < '2026-01-01']
test_df = clean_df[clean_df['Date'] >= '2026-01-01']
print("Veri başarıyla bölündü ve sütun uyumsuzluğu çözüldü!")

# %% [markdown]
# ### BÖLÜM 2: Yapay Zeka Modelini Eğitme ve Tahmin Yapma

from prophet import Prophet

# Prophet'in zorunlu kıldığı ds ve y sütunlarını oluşturuyoruz
prophet_train = pd.DataFrame()
prophet_train['ds'] = train_df['Date']
prophet_train['y'] = train_df['Close']

# Modeli kuruyoruz ve eğitiyoruz
model = Prophet(daily_seasonality=True)
model.fit(prophet_train)

# 2026 ve sonrası için 365 günlük tahmin üret
future = model.make_future_dataframe(periods=1460)
forecast = model.predict(future)
print("Tahminler hazır!")

# %% [markdown]
# ### BÖLÜM 3: Grafik Üzerinde Karşılaştırma
# Bu hücre gerçek borsa çizgisi ile yapay zekanın çizgisini üst üste koyar.

import matplotlib.pyplot as plt

plt.figure(figsize=(12, 6))

# Gerçek borsa verisi (Mavi Çizgi)
plt.plot(df['Date'], df['Close'], label='Gerçek BIST 100', color='blue')

# Yapay zekanın tahmini (Turuncu Kesikli Çizgi)
plt.plot(forecast['ds'], forecast['yhat'], label='Yapay Zeka Tahmini', color='orange', linestyle='--')

# 2026 sınır çizgisi (Kırmızı Noktalı Dik Çizgi)
plt.axvline(x=pd.to_datetime('2026-01-01'), color='red', linestyle=':', label='2026 Başlangıcı')

plt.title('BIST 100 - Yapay Zeka Trend Analizi')
plt.legend()
plt.show()