function psnr = calculatePSNR(image1, image2)
    % CALCULATEPSNR - Calculate PSNR between two images
    mse = mean((image1(:) - image2(:)).^2);
    if mse == 0
        psnr = 100; % Infinite PSNR
    else
        psnr = 10 * log10(1^2 / mse);
    end
end

function score = calculateSecurityScore(image)
    % CALCULATESECURITYSCORE - Simplified security metric
    % Based on statistical moments that steganalyzers detect
    
    % Calculate moments
    meanVal = mean(image(:));
    variance = var(image(:));
    skewnessVal = skewness(image(:));
    kurtosisVal = kurtosis(image(:));
    
    % Calculate co-occurrence matrix features (simplified)
    [h, w] = size(image);
    quantized = round(image * 16); % Quantize to 16 levels
    
    % Horizontal differences
    diffH = abs(diff(quantized, 1, 2));
    diffHFeatures = [mean(diffH(:)), var(diffH(:))];
    
    % Vertical differences
    diffV = abs(diff(quantized, 1, 1));
    diffVFeatures = [mean(diffV(:)), var(diffV(:))];
    
    % Combine features into security score
    % Lower score = more secure (more natural statistics)
    features = [meanVal, variance, skewnessVal, kurtosisVal, diffHFeatures, diffVFeatures];
    referenceFeatures = [0.5, 0.08, 0, 3, 0.5, 0.08, 0.5, 0.08]; % Reference for natural image
    
    score = sqrt(mean((features - referenceFeatures).^2));
end

function grad = calculateQualityGradient(current, target)
    % CALCULATEQUALITYGRADIENT - Gradient for PSNR improvement
    % Simple L2 loss gradient
    grad = 2 * (current - target);
    
    % Normalize gradient
    gradNorm = sqrt(sum(grad(:).^2));
    if gradNorm > 0
        grad = grad / gradNorm;
    end
end

function grad = calculateSecurityGradient(image)
    % CALCULATESECURITYGRADIENT - Gradient for security improvement
    % Encourages natural statistical properties
    
    [M, N] = size(image);
    grad = zeros(M, N);
    
    % Encourage smoothness in low-frequency components
    for i = 2:M-1
        for j = 2:N-1
            laplacian = image(i-1,j) + image(i+1,j) + image(i,j-1) + image(i,j+1) - 4*image(i,j);
            grad(i,j) = -0.1 * laplacian; % Negative for minimization
        end
    end
    
    % Normalize gradient
    gradNorm = sqrt(sum(grad(:).^2));
    if gradNorm > 0
        grad = grad / gradNorm;
    end
end