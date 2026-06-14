% Script: compare_models_r2.m
% Computes R² for an ANN, Random Forest, and Gradient‐Boosted Trees (as an XGBoost analog)
% on the dataset “P5 3 cleaned.xlsx” with inputs [is_holiday, flu_index, competitor_price]
% and output units_sold.

%% 1) Load & preprocess data
T = readtable("C:\Users\adith\OneDrive\Desktop\3-2\ASC\Project\ANN\S1P1 ANN.xlsx");
% Remove any rows where the target is missing
T = rmmissing(T, 'DataVariables', 'units_sold');

% Extract feature matrix and target vector
X = T{:, {'is_holiday','flu_index','competitor_price'}};
y = T.units_sold;

% Handle missing feature values by replacing with column means
for j = 1:size(X,2)
    col = X(:,j);
    if any(isnan(col))
        col(isnan(col)) = mean(col(~isnan(col)));
        X(:,j) = col;
    end
end

%% 2) Train/test split (70% train, 30% test)
cv = cvpartition(numel(y), 'HoldOut', 0.30);
trainIdx = training(cv);
testIdx  = test(cv);

Xtrain = X(trainIdx, :);
ytrain = y(trainIdx);
Xtest  = X(testIdx,  :);
ytest  = y(testIdx);

%% 3) ANN (MLP) regression
% Create a feedforward network with one hidden layer of 10 neurons
hiddenLayerSize = 10;
net = fitnet(hiddenLayerSize, 'trainlm');  % Levenberg‐Marquardt backprop
net.trainParam.showWindow = false;         % Disable GUI
net.divideParam.trainRatio = 0.70;
net.divideParam.valRatio   = 0.15;
net.divideParam.testRatio  = 0.15;

% Train (inputs must be column‐oriented)
[net, ~] = train(net, Xtrain', ytrain');
yPredANN = net(Xtest')';
    
%% 4) Random Forest regression
% Use 100 trees
nTrees = 100;
RFmodel = TreeBagger(nTrees, Xtrain, ytrain, ...
    'Method','regression', ...
    'OOBPrediction','off');
yPredRF = predict(RFmodel, Xtest);

%% 5) Gradient‐Boosted Trees (LSBoost as XGBoost analog)
GBmodel = fitrensemble(Xtrain, ytrain, ...
    'Method','LSBoost', ...
    'NumLearningCycles',100, ...
    'Learner','tree');
yPredGB = predict(GBmodel, Xtest);

%% 6) Compute R² for each model
SS_res_ann = sum((ytest - yPredANN).^2);
SS_res_rf  = sum((ytest - yPredRF ).^2);
SS_res_gb  = sum((ytest - yPredGB ).^2);

SS_tot = sum((ytest - mean(ytest)).^2);

R2_ANN = 1 - SS_res_ann/SS_tot;
R2_RF  = 1 - SS_res_rf /SS_tot;
R2_GB  = 1 - SS_res_gb /SS_tot;

%% 7) Display results
fprintf('R² Scores on Test Set:\n');
fprintf('  ANN (MLP)              : %.4f\n', R2_ANN);
fprintf('  Random Forest          : %.4f\n', R2_RF);
fprintf('  Gradient Boosted Trees : %.4f\n', R2_GB);