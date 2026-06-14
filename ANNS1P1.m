%% Load Training and Test Data
train_data = readmatrix('C:\Users\adith\OneDrive\Desktop\3-2\ASC\Project\ANN\S1P1 TRAIN.xlsx');
test_data = readmatrix('C:\Users\adith\OneDrive\Desktop\3-2\ASC\Project\ANN\S1P1 TEST.xlsx');

% Features: on_hand_units (col 3), is_holiday (col 4), Target: units_sold (col 5)
X_train = train_data(:, 2:4)';  
Y_train = train_data(:, 5)';

X_test = test_data(:, 2:4)';
Y_test = test_data(:, 5)';

rng(0);  % For reproducibility

%% Create and Train Feedforward Network
net = feedforwardnet([3], 'trainlm');
net.layers{1}.transferFcn = 'logsig';
net.layers{2}.transferFcn = 'purelin';

[net, tr] = train(net, X_train, Y_train);
figure; plotperform(tr);

%% Predict on Test Data and Show Actual vs Predicted
Y_pred_test = net(X_test);

disp('--- Test Data: Actual vs Predicted Units Sold ---');
test_results = table((1:length(Y_test))', Y_test', Y_pred_test', ...
    'VariableNames', {'Sample', 'Actual_Units_Sold', 'Predicted_Units_Sold'});
disp(test_results);

figure;
plot(Y_test, 'b-o'); hold on;
plot(Y_pred_test, 'r-*');
legend('Actual', 'Predicted');
xlabel('Sample Index');
ylabel('Units Sold');
title('Test Data: Actual vs Predicted');
grid on;

start_day = 91;  % April 1 (assuming Jan 1 = 1)
end_day = 105;   % April 15
days = (start_day:end_day)';

feature2 = ones(length(days), 1);

X_forecast = [days, feature2]';
Y_forecast = net(X_forecast);

dates = datetime(2024, 4, 1:15);  % Adjust year if needed
forecast_table = table(dates', Y_forecast', 'VariableNames', {'Date',
'Forecasted_Units'});
disp(forecast_table);
