function verifyEmbedding()
    % TEST FUNCTION: verifyEmbedding
    % Create simple test image
    testImg = im2double(imread('cameraman.tif'));
    if size(testImg, 3) == 3
        testImg = rgb2gray(testImg);
    end
    testImg = testImg(1:128, 1:128);  % 128x128 for quick test
    
    % Simple secret message
    secretBits = [1 0 1 1 0 1 0 0 1 1];  % 10 bits
    
    % Simple config
    config.T1 = 3;
    config.T2 = 8;
    config.baseBlockSize = 4;
    config.modulusHigh = 8;
    config.modulusMed = 5;
    config.modulusLow = 3;
    config.embeddingThreshold = 0.8;
    
    % Embed
    [I_embedded, LM1, configUsed] = adaptiveCoreEmbed(testImg, secretBits, config);
    
    % Check if anything was embedded
    diff = sum(abs(I_embedded(:) - testImg(:)));
    fprintf('Test: Total pixel difference = %f\n', diff);
    fprintf('Test: Maximum pixel difference = %f\n', max(abs(I_embedded(:) - testImg(:))));
    
    if diff > 0
        fprintf('SUCCESS: Data was embedded!\n');
        changedPixels = sum(I_embedded(:) ~= testImg(:));
        fprintf('  Changed pixels: %d (%.1f%%)\n', changedPixels, 100*changedPixels/numel(testImg));
        
        % Visual check
        figure;
        subplot(1,3,1); imshow(testImg); title('Original');
        subplot(1,3,2); imshow(I_embedded); title('Embedded');
        subplot(1,3,3); 
        diffImg = abs(I_embedded - testImg) * 50;  % Amplify difference
        imshow(diffImg); title('Difference (x50)');
        
    else
        fprintf('FAIL: No data embedded\n');
        fprintf('  Check block classification thresholds\n');
        fprintf('  Try decreasing T1 and T2 further\n');
    end
end