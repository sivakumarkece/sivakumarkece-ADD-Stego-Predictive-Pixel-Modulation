% SECTION_4_VISUALIZATION_AND_EVALUATION
%% ============================================
%% SECTION 4: VISUALIZE RESULTS AND EVALUATE
%% ============================================
fprintf('\n=== VISUALIZING TRAINING RESULTS ===\n');

% 4.1 PLOT TRAINING PROGRESS
figure('Position', [100, 100, 1200, 500]);

% Loss plot
subplot(1, 2, 1);
plot(1:length(lossHistory), lossHistory, 'b-', 'LineWidth', 2);
xlabel('Epoch');
ylabel('Loss');
title('Adversarial Loss During Training');
grid on;

% PSNR plot
subplot(1, 2, 2);
plot(1:length(psnrHistory), psnrHistory, 'r-', 'LineWidth', 1);
xlabel('Training Batch');
ylabel('PSNR (dB)');
title('Image Quality (PSNR) During Training');
grid on;
ylim([25, 35]);

% 4.2 TEST ON SAMPLE IMAGES
fprintf('\n=== TESTING ON SAMPLE IMAGES ===\n');

% Select a few test images
testIndices = 1:min(4, numTrainImages);

figure('Position', [100, 100, 1200, 600]);
for i = 1:length(testIndices)
    idx = testIndices(i);
    
    % Get images
    testStage1 = stage1Images(:,:,:,idx);
    testOriginal = originalImages(:,:,:,idx);
    
    % Convert to dlarray
    dlTestStage1 = dlarray(single(testStage1), 'SSCB');
    
    % Generate perturbation
    delta = forward(attackerNet, dlTestStage1);
    dlTestStage2 = dlTestStage1 + delta;
    testStage2 = extractdata(dlTestStage2);
    
    % Calculate metrics
    psnrBefore = psnr(testStage1, testOriginal);
    psnrAfter = psnr(testStage2, testOriginal);
    
    % Display results
    subplot(3, length(testIndices), i);
    imshow(testOriginal, []);
    title(sprintf('Original\nImage %d', idx));
    
    subplot(3, length(testIndices), i + length(testIndices));
    imshow(testStage1, []);
    title(sprintf('Stage1 (Stego)\nPSNR: %.2f dB', psnrBefore));
    
    subplot(3, length(testIndices), i + 2*length(testIndices));
    imshow(testStage2, []);
    title(sprintf('Stage2 (Adversarial)\nPSNR: %.2f dB', psnrAfter));
end

% 4.3 CALCULATE ATTACK SUCCESS METRICS
fprintf('\n=== CALCULATING ATTACK SUCCESS METRICS ===\n');

function results = evaluateAttackSuccess(attackerNet, stage1Images, originalImages, config)
    numTest = min(16, size(stage1Images, 4));  % Test on subset
    results.psnrValues = zeros(numTest, 1);
    results.attackSuccess = false(numTest, 1);
    
    for i = 1:numTest
        % Generate adversarial image
        dlStage1 = dlarray(single(stage1Images(:,:,:,i)), 'SSCB');
        delta = forward(attackerNet, dlStage1);
        dlStage2 = max(min(dlStage1 + delta, 1), 0);
        stage2Img = extractdata(dlStage2);
        
        % Calculate PSNR
        results.psnrValues(i) = psnr(stage2Img, originalImages(:,:,:,i));
        
        % Check if attack is successful (PSNR > threshold)
        results.attackSuccess(i) = results.psnrValues(i) >= config.psnrTarget;
    end
    
    % Calculate statistics
    results.avgPSNR = mean(results.psnrValues);
    results.successRate = mean(results.attackSuccess) * 100;
end

% Run evaluation
testResults = evaluateAttackSuccess(attackerNet, stage1Images, originalImages, config);

fprintf('Attack Success Evaluation:\n');
fprintf('  Average PSNR: %.2f dB\n', testResults.avgPSNR);
fprintf('  Attack Success Rate (PSNR > %d dB): %.1f%%\n', ...
        config.psnrTarget, testResults.successRate);

% 4.4 SAVE FINAL MODEL
save(fullfile(dataRoot, 'add_stego_stage2_final_model.mat'), ...
     'attackerNet', 'lossHistory', 'psnrHistory', 'config', 'testResults');

fprintf('\n=== IMPLEMENTATION COMPLETE ===\n');
fprintf('Final model saved to: %s\n', ...
        fullfile(dataRoot, 'add_stego_stage2_final_model.mat'));