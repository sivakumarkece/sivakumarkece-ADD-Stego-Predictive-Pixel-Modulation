function [I_enhanced, metrics] = adversarialSecurityOptimization(I_original, I_stage1, config)
    % ADVERSARIALSECURITYOPTIMIZATION - Main Stage 2 algorithm
    % Uses gradient-based optimization to improve security while maintaining quality
    
    [M, N] = size(I_original);
    I_enhanced = I_stage1;
    
    % Initialize metrics
    metrics.iterations = 0;
    metrics.psnr = calculatePSNR(I_stage1, I_original);
    metrics.ssim = ssim(I_stage1, I_original);
    metrics.securityScore = calculateSecurityScore(I_stage1);
    
    % Create optimization history tracking
    history.psnr = zeros(config.maxIterations, 1);
    history.security = zeros(config.maxIterations, 1);
    history.totalLoss = zeros(config.maxIterations, 1);
    
    % Define loss function weights
    alpha = config.qualityWeight;    % PSNR improvement weight
    beta = config.securityWeight;    % Security improvement weight
    
    % --- OPTIMIZATION LOOP ---
    for iter = 1:config.maxIterations
        % 1. Calculate current metrics
        currentPSNR = calculatePSNR(I_enhanced, I_original);
        currentSecurity = calculateSecurityScore(I_enhanced);
        
        % 2. Calculate gradients for quality improvement
        qualityGrad = calculateQualityGradient(I_enhanced, I_original);
        
        % 3. Calculate gradients for security improvement (simplified)
        securityGrad = calculateSecurityGradient(I_enhanced);
        
        % 4. Combine gradients with weights
        totalGrad = alpha * qualityGrad - beta * securityGrad;
        
        % 5. Apply update with learning rate
        I_enhanced = I_enhanced - config.learningRate * totalGrad;
        
        % 6. Clip to valid range [0, 1]
        I_enhanced = max(0, min(1, I_enhanced));
        
        % 7. Track progress
        history.psnr(iter) = currentPSNR;
        history.security(iter) = currentSecurity;
        history.totalLoss(iter) = alpha * (1/currentPSNR) + beta * currentSecurity;
        
        % 8. Check convergence
        if iter > 10
            psnrChange = abs(history.psnr(iter) - history.psnr(iter-10));
            if psnrChange < 0.1 && history.totalLoss(iter) > history.totalLoss(iter-1)
                break;
            end
        end
    end
    
    % Final metrics
    metrics.iterations = iter;
    metrics.psnr = calculatePSNR(I_enhanced, I_original);
    metrics.ssim = ssim(I_enhanced, I_original);
    metrics.securityScore = calculateSecurityScore(I_enhanced);
    metrics.history = history(1:iter, :);
    
    fprintf('      Optimized over %d iterations: PSNR %.2f -> %.2f dB\n', ...
            iter, calculatePSNR(I_stage1, I_original), metrics.psnr);
end

function [I_refined, metrics] = simpleQualityRefinement(I_original, I_stage1, config)
    % SIMPLEQUALITYREFINEMENT - Alternative Stage 2 method
    % Focuses on quality improvement through selective pixel refinement
    
    [M, N] = size(I_original);
    I_refined = I_stage1;
    
    % Calculate initial error map
    errorMap = abs(I_stage1 - I_original);
    
    % Identify pixels with largest errors (worst quality regions)
    errorThreshold = prctile(errorMap(:), 90); % Top 10% errors
    badPixels = errorMap > errorThreshold;
    
    % Count affected pixels
    numBadPixels = sum(badPixels(:));
    fprintf('      Found %d pixels (%.1f%%) with high error\n', ...
            numBadPixels, 100*numBadPixels/(M*N));
    
    % Create refined version through weighted averaging
    for i = 2:M-1
        for j = 2:N-1
            if badPixels(i, j)
                % Get local neighborhood
                neighborhood = I_stage1(i-1:i+1, j-1:j+1);
                originalNeighborhood = I_original(i-1:i+1, j-1:j+1);
                
                % Calculate local statistics
                localMean = mean(neighborhood(:));
                localStd = std(neighborhood(:));
                originalMean = mean(originalNeighborhood(:));
                
                % Apply adaptive refinement
                if localStd > 0.05  % High texture area
                    % Preserve texture but reduce error
                    refinement = 0.3 * originalMean + 0.7 * I_stage1(i, j);
                else  % Smooth area
                    % Stronger correction toward original
                    refinement = 0.6 * originalMean + 0.4 * I_stage1(i, j);
                end
                
                I_refined(i, j) = refinement;
            end
        end
    end
    
    % Final clipping
    I_refined = max(0, min(1, I_refined));
    
    % Calculate metrics
    metrics.iterations = 1;  % Single-pass method
    metrics.psnr = calculatePSNR(I_refined, I_original);
    metrics.ssim = ssim(I_refined, I_original);
    metrics.securityScore = calculateSecurityScore(I_refined);
    
    fprintf('      Quality refinement: PSNR %.2f -> %.2f dB\n', ...
            calculatePSNR(I_stage1, I_original), metrics.psnr);
end