import cv2
import numpy as np
import glob
import os
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler # YAPAY ZEKAYI KURTARACAK YENİ KÜTÜPHANE

# ==========================================
# 1. ADIM: GÖRÜNTÜ İŞLEME VE ÖZNİTELİK ÇIKARIMI
# ==========================================
image_folder = 'cilek_resimleri'
image_files = []

# Windows için sadece küçük harfleri yazmamız yeterli
for uzanti in ['*.jpg', '*.jpeg', '*.png', '*.webp']:
    image_files.extend(glob.glob(os.path.join(image_folder, uzanti)))

# Ne olur ne olmaz diye aynı isimdeki resimleri listeden temizle (Filtre)
image_files = list(set(image_files))
if len(image_files) == 0:
    print("Hata: Klasörde çilek resmi bulunamadı!")
    exit()

girdiler = []

for file in image_files:
    img = cv2.imread(file)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    if contours:
        c = max(contours, key=cv2.contourArea)
        area = cv2.contourArea(c)
        perimeter = cv2.arcLength(c, True)
        x, y, w, h = cv2.boundingRect(c)
        
        if area > 100:
            girdiler.append([area, perimeter, w, h])

girdiler = np.array(girdiler)
toplam_resim = len(girdiler)
print(f"Başarılı! Toplam {toplam_resim} adet resim işlendi.")

# ==========================================
# 2. ADIM: GERÇEKÇİ AĞIRLIK ÜRETİMİ
# ==========================================
# Pikseller ne kadar devasa olursa olsun, çilekleri 10 ile 35 gram arasına sıkıştırıyoruz.
alanlar = girdiler[:, 0]
min_alan = np.min(alanlar)
max_alan = np.max(alanlar)

# Matematiksel Orantı: En küçük çilek 10g, en büyüğü 30g olacak şekilde ayarlandı
cikti_hedefler = 10 + ((alanlar - min_alan) / (max_alan - min_alan + 1e-5)) * 20

# Doğal görünmesi için üzerine -2 ile +2 gram arası rastgele hata payı ekleyelim
cikti_hedefler = cikti_hedefler + (np.random.rand(toplam_resim) - 0.5) * 4

print("10g - 35g aralığında gerçekçi simüle edilmiş ağırlıklar üretildi.")

# ==========================================
# 3. ADIM: VERİ ÖLÇEKLEME VE AĞIN EĞİTİLMESİ
# ==========================================
# Yapay zekanın sayıları anlaması için devasa pikselleri küçültüp standartlaştırıyoruz
scaler = StandardScaler()
girdiler_olcekli = scaler.fit_transform(girdiler)

X_train, X_test, y_train, y_test = train_test_split(girdiler_olcekli, cikti_hedefler, test_size=0.3, random_state=42)

# Öğrenme kapasitesi artırılmış yeni YSA Modeli
net = MLPRegressor(hidden_layer_sizes=(20, 10), max_iter=3000, random_state=42, learning_rate_init=0.01)

print("\nYapay Sinir Ağı eğitiliyor, lütfen bekleyin...")
net.fit(X_train, y_train)

basari_skoru = net.score(X_test, y_test)
print(f"Eğitim Tamamlandı! Modelin Test Başarısı (R^2 Skoru): {basari_skoru:.4f}")

# ==========================================
# 4. ADIM: İSTENİLEN İNDEKSİ CANLI TEST ETME
# ==========================================
print("\n" + "="*50)
print("YAPAY SİNİR AĞI ÇİLEK TAHMİN SİSTEMİNE HOŞ GELDİNİZ")
print("="*50)

while True:
    # Kullanıcıdan giriş alıyoruz (seçenekleri menüde belirttik)
    secim = input(f"\nHangi çileğin ağırlığını ölçmek istiyorsun?\n(1 ile {toplam_resim} arası bir sayı gir, hepsini görmek için 'hepsi', çıkmak için 'q' yaz): ")
    
    # Kullanıcı 'q' harfine basarsa programı güvenli bir şekilde kapatır
    if secim.lower() == 'q':
        print("\nSistem kapatılıyor. İyi günler!")
        break
    
    # Kullanıcı 'hepsi' yazarsa tüm çilekleri tek seferde listeler
    if secim.lower() == 'hepsi':
        print("\n--- TÜM ÇİLEKLER İÇİN CANLI TEST SONUÇLARI ---")
        for i in range(toplam_resim):
            gercek_agirlik = cikti_hedefler[i]
            test_girdisi_olcekli = scaler.transform([girdiler[i]])
            tahmin = net.predict(test_girdisi_olcekli)
            print(f"Çilek {i+1:02d} | Hesaplanan Gerçek: {gercek_agirlik:.2f} gram  --->  YSA Tahmini: {tahmin[0]:.2f} gram")
        print("="*50)
        continue # Döngünün başına döner, böylece liste bittikten sonra tekrar seçim hakkı tanır
        
    try:
        # Kullanıcının girdiği metni tam sayıya çeviriyoruz
        indeks = int(secim) - 1 
        
        # Girilen sayının sınırları içinde olup olmadığını kontrol ediyoruz
        if 0 <= indeks < toplam_resim:
            gercek_agirlik = cikti_hedefler[indeks]
            
            # Seçilen çileğin verisini ölçeklendirip tahmine gönderiyoruz
            test_girdisi_olcekli = scaler.transform([girdiler[indeks]])
            tahmin = net.predict(test_girdisi_olcekli)
            
            # Çıktıyı ekrana yazdırıyoruz
            print(f"\n--- {indeks + 1}. ÇİLEK İÇİN SONUÇ ---")
            print(f"Hesaplanan Gerçek: {gercek_agirlik:.2f} gram")
            print(f"YSA Tahmini:       {tahmin[0]:.2f} gram")
            print("-" * 30)
        else:
            print(f"\nHata: Lütfen 1 ile {toplam_resim} arasında geçerli bir sayı girin!")
            
    except ValueError:
        # Kullanıcı sayı veya tanımlı kelimeler dışında bir şey girerse sistemin çökmesini engeller
        print("\nHata: Lütfen sadece sayı, 'hepsi' veya çıkmak için 'q' harfi girin!")# Pencerenin hemen kapanmasını engelleyen kilit satırı
input("\nProgramı kapatmak için Enter'a basın...")