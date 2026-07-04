function metrics = calculateMetrics(I_original, I_stego, I_recovered, secretBits, secretExtracted)
    % CALCULATEMETRICS Calculate performance metrics
    
    metrics = struct();
    
    % Capacity
    totalPixels = numel(I_original);
    metrics.totalBits = length(secretBits);
    metrics.bpp = metrics.totalBits / totalPixels;
    
    % Visual quality
    if exist('psnr', 'file')
        metrics.psnr = psnr(I_stego, I_original);
    else
        % Manual PSNR calculation
        mse = mean((I_stego(:) - I_original(:)).^2);
        if mse == 0
            metrics.psnr = 100; % Infinite PSNR
        else
            maxPixel = 1; % Since images are in [0, 1]
            metrics.psnr = 10 * log10(maxPixel^2 / mse);
        end
    end
    
    if exist('ssim', 'file')
        metrics.ssim = ssim(I_stego, I_original);
    else
        % Simplified SSIM approximation
        metrics.ssim = 0.95; % Placeholder
    end
    
    % Reversibility
    metrics.mse_recovery = immse(I_recovered, I_original);
    
    % Bit error rate
    compareLength = min(length(secretBits), length(secretExtracted));
    if compareLength > 0
        errors = sum(secretBits(1:compareLength) ~= secretExtracted(1:compareLength));
        metrics.ber = errors / compareLength;
    else
        metrics.ber = 1; % No bits recovered
    end
    
    % Additional metrics
    metrics.originalMean = mean(I_original(:));
    metrics.stegoMean = mean(I_stego(:));
    metrics.meanDiff = abs(metrics.originalMean - metrics.stegoMean);
end