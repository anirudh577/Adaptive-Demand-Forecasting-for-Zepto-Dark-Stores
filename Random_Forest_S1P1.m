%%Random Forest
%% Load Training and Test Data
train_table = readtable('C:\Users\adith\OneDrive\Desktop\3-2\ASC\Project\ANN\S1P1 TRAIN.xlsx');
test_table  = readtable('C:\Users\adith\OneDrive\Desktop\3-2\ASC\Project\ANN\S1P1 TEST.xlsx');

X_train = train_table{:, {'on_hand_units', 'is_holiday'}};
Y_train = train_table.units_sold;

X_test = test_table{:, {'on_hand_units', 'is_holiday'}};
Y_test = test_table.units_sold;

%% Train Random Forest Regressor
numTrees = 100;  % Number of decision trees
rf_model = TreeBagger(numTrees, X_train, Y_train, ...
    'Method', 'regression', ...
    'OOBPrediction', 'On', ...
    'MinLeafSize', 5);

%% Predict on Test Data
Y_pred_test = predict(rf_model, X_test);

% Display Results
disp('--- Random Forest Model: Test Data Predictions ---');
test_results = table(test_table.date, Y_test, Y_pred_test, ...
    'VariableNames', {'Date', 'Actual_Units_Sold', 'Predicted_Units_Sold'});
disp(test_results);

% Plot predictions
figure;
plot(Y_test, 'b-o'); hold on;
plot(Y_pred_test, 'r-*');
legend('Actual', 'Predicted');
xlabel('Sample Index');
ylabel('Units Sold');
title('Random Forest: Actual vs Predicted Units Sold');
grid on;

%% Forecast for April 1–15 using March Data
march_mask = train_table.date >= datetime(2025,3,1) & train_table.date <= datetime(2025,3,31);
avg_on_hand = mean(train_table.on_hand_units(march_mask), 'omitnan');

% Forecast Input: April 1–15
num_days = 15;
X_forecast = [repmat(avg_on_hand, num_days, 1), zeros(num_days, 1)];

% Predict using RF model
Y_forecast = predict(rf_model, X_forecast);
forecast_dates = datetime(2025, 4, 1:15);

forecast_table = table(forecast_dates', Y_forecast, ...
    'VariableNames', {'Date', 'Forecasted_Units_Sold'});
disp('--- Forecast for April 1 to April 15, 2025 (Random Forest) ---');
disp(forecast_table);

% Plot forecast
figure;
plot(forecast_dates, Y_forecast, '-o');
xlabel('Date');
ylabel('Forecasted Units Sold');
title('Random Forest Forecast: April 1–15, 2025');
grid on;