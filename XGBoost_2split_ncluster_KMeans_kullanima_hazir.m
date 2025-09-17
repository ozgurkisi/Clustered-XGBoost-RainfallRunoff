%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% ------------------------------
%       XGBOOST + KMEANS KÜMELEME 
%   Eğitim ve Test Aşamasında K-Means Kullanımı ile XGBoost Modeli
% ------------------------------
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clc;
clear all;

% **Verileri Yükle**
load d.dat;
load dt.dat;

% **Eğitim ve Test Verilerini Tanımla**
X1(:,1:37)  = d(:,1:37);
X1(:,38:41) = d(:,40:43);
T1          = d(:,44);

X3(:,1:37)  = dt(:,1:37);
X3(:,38:41) = dt(:,40:43);
T3          = dt(:,44);

% **K-Means Kümeleme - Eğitim Aşaması**
X = d(:, [37 44]);  % **Kümeler için kullanılan özellikleri DÜZGÜN SEÇİN**
[N, n] = size(X);
cluster_n = 3; % Küme sayısı

% **K-Means Kümeleme**
[label, centers] = kmeans(X, cluster_n, 'Replicates', 10, 'Display', 'final');

disp(['K-Means tarafından belirlenen küme sayısı: ', num2str(cluster_n)]);

% **🎯 K-Means Kümeleme Sonuçlarını Görselleştir**
figure;
hold on;
colors = {'r.', 'b.', 'g.', 'm.', 'c.', 'y.', 'k.', 'w.'}; 

for i = 1:cluster_n
    plot(X(label == i, 1), X(label == i, 2), colors{mod(i-1, length(colors)) + 1}, 'MarkerSize', 10);
end

plot(centers(:,1), centers(:,2), 'ko', 'MarkerSize', 12, 'LineWidth', 2);

title('K-Means Kümeleme Sonuçları')
xlabel('Özellik 37')
ylabel('Özellik 41')
legend(arrayfun(@(i) sprintf('Küme %d', i), 1:cluster_n, 'UniformOutput', false))
hold off;

% ---------------------------------
% HER KÜME İÇİN AYRI XGBOOST MODELİ EĞİTME
% ---------------------------------
models = cell(cluster_n,1);
errors_train = zeros(cluster_n, 4);  

for i = 1:cluster_n
    X_cluster = X1(label == i, :);  % İlgili kümeye ait verileri al
    Y_cluster = T1(label == i);      % Çıkış değişkenlerini al

    if isempty(X_cluster)
        warning(['Cluster ', num2str(i), ' is empty. Skipping XGBoost training.']);
        continue;
    end

    % **XGBoost Modelini Eğit**
    models{i} = fitrensemble(X_cluster, Y_cluster, ...
        'Method', 'LSBoost', ...
        'NumLearningCycles', 100, ...
        'Learners', 'tree');

    % **Eğitim hatalarını hesapla**
    Y_train_pred = predict(models{i}, X_cluster);
    Y_train_pred(Y_train_pred < 0) = 0;  

    RMSE_train = sqrt(mean((Y_train_pred - Y_cluster).^2));
    MAE_train = mean(abs(Y_train_pred - Y_cluster));
    R2_train = corrcoef(Y_train_pred, Y_cluster); R2_train = R2_train(1,2)^2;
    NSE_train = 1 - (sum((Y_train_pred - Y_cluster).^2) / sum((Y_cluster - mean(Y_cluster)).^2));

    errors_train(i,:) = [RMSE_train, MAE_train, R2_train, NSE_train];
end

% ---------------------------------
% TEST AŞAMASI - HER YENİ VERİ GELDİĞİNDE K-MEANS KULLANARAK KÜME BELİRLEME
% ---------------------------------
[Nt, nt] = size(X3);
Y_test_pred = zeros(Nt,1); 

% HER TEST VERİSİ GELDİĞİNDE K-MEANS İLE KÜME BELİRLEME VE TAHMİN
for i = 1:Nt
    test_point = X3(i, [37 41]); % **TEST İÇİN DOĞRU SÜTUNLARI KULLAN**

    % Test verisini kümelere ayırmak için K-Means merkezlerine olan mesafeleri hesapla
    distances = sum((centers - test_point).^2, 2);
    
    % En yakın küme merkezini belirle
    [~, cluster_id] = min(distances);

    % Eğer model o küme için yoksa atla
    if isempty(models{cluster_id})
        warning(['No model for cluster ', num2str(cluster_id), '. Skipping prediction.']);
        continue;
    end

    % XGBoost Modeli ile Tahmin Yap
    Y_test_pred(i) = predict(models{cluster_id}, X3(i, :));
end

% Negatif Tahminleri 0 Yap
Y_test_pred(Y_test_pred < 0) = 0;

% ---------------------------------
% TEST HATALARINI HESAPLA
% ---------------------------------
RMSE_test = sqrt(mean((Y_test_pred - T3).^2));
MAE_test = mean(abs(Y_test_pred - T3));
R2_test = corrcoef(Y_test_pred, T3); R2_test = R2_test(1,2)^2;
NSE_test = 1 - (sum((Y_test_pred - T3).^2) / sum((T3 - mean(T3)).^2));

errors_test = [RMSE_test, MAE_test, R2_test, NSE_test];

% ---------------------------------
% HATALARI CSV DOSYASINA KAYDET
% ---------------------------------
filename = ['errors_KMeans_XGBoost_3Q.csv'];
fid = fopen(filename, 'w');

% Başlık
fprintf(fid, 'Cluster,RMSE,MAE,R2,NSE\n');

% Eğitim hatalarını yaz
for i = 1:cluster_n
    fprintf(fid, '%d, %f, %f, %f, %f\n', i, errors_train(i,1), errors_train(i,2), errors_train(i,3), errors_train(i,4));
end

% Test hatalarını yaz
fprintf(fid, 'Test, %f, %f, %f, %f\n', errors_test(1), errors_test(2), errors_test(3), errors_test(4));

fclose(fid);
disp(['Errors saved to: ', filename]);

% ---------------------------------
% SONUÇLARI SCATTER PLOT İLE GÖSTERME
% ---------------------------------
figure(11)
scatter(T3, Y_test_pred, 'filled')
xlabel('Gerçek Değerler')
ylabel('Tahmin Edilen Değerler')
title('K-Means + XGBoost Tahmin Sonuçları')
grid on    
