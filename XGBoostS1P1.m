%%XGBoost
%% Load Training and Test Data
train_table = readtable('C:\Users\adith\OneDrive\Desktop\3-2\oscm\Project\ANN\S1P1 TRAIN.xlsx');
test_table  = readtable('C:\Users\adith\OneDrive\Desktop\3-2\oscm\Project\ANN\S1P1 TEST.xlsx');

X_train = train_table{:, {'on_hand_units', 'is_holiday'}};
Y_train = train_table.units_sold;

X_test = test_table{:, {'on_hand_units', 'is_holiday'}};
Y_test = test_table.units_sold;

%% Train XGBoost-like model using LSBoost
xgb_model = fitrensemble(X_train, Y_train, ...
    'Method', 'LSBoost', ...
    'NumLearningCycles', 100, ...
    'Learners', templateTree('MaxNumSplits', 10), ...
    'LearnRate', 0.1);

%% Predict on Test Set
Y_pred_test = predict(xgb_model, X_test);

% Display results
disp('--- XGBoost-style Model: Test Data Predictions ---');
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
title('XGBoost: Actual vs Predicted Units Sold');
grid on;

%% Forecast for April 1–15 using March Data
march_mask = train_table.date >= datetime(2025,3,1) & train_table.date <= datetime(2025,3,31);
avg_on_hand = mean(train_table.on_hand_units(march_mask), 'omitnan');

% Forecast input: April 1 to 15, all is_holiday = 0
num_days = 15;
X_forecast = [repmat(avg_on_hand, num_days, 1), zeros(num_days, 1)];

% Predict forecasted units
Y_forecast = predict(xgb_model, X_forecast);
forecast_dates = datetime(2025, 4, 1:15);

forecast_table = table(forecast_dates', Y_forecast, ...
    'VariableNames', {'Date', 'Forecasted_Units_Sold'});
disp('--- Forecast for April 1 to April 15, 2025 (XGBoost-style) ---');
disp(forecast_table);

% Plot forecast
figure;
plot(forecast_dates, Y_forecast, '-o');
xlabel('Date');
ylabel('Forecasted Units Sold');
title('XGBoost Forecast: April 1–15, 2025');
grid on;