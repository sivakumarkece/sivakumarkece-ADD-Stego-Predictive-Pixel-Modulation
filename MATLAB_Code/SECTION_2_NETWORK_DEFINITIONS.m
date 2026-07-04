%% ============================================
%% SECTION 2: DEFINE THE ATTACKER NETWORK (U-Net) - CORRECTED
%% ============================================
fprintf('\n=== Building Attacker Network (Perturbation Generator) ===\n');

% 2.1 CREATE A SIMPLE U-NET FOR PERTURBATION GENERATION
function lgraph = createAttackerNetwork(inputSize)
    % inputSize: [height, width, channels]
    
    % Create layers with proper initialization
    layers = [
        imageInputLayer(inputSize, 'Name', 'input', 'Normalization', 'none')
        
        % Encoder (downsampling path)
        convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv1')
        reluLayer('Name', 'relu1')
        convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv2')
        reluLayer('Name', 'relu2')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool1')
        
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv3')
        reluLayer('Name', 'relu3')
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv4')
        reluLayer('Name', 'relu4')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'pool2')
        
        % Bottleneck
        convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv5')
        reluLayer('Name', 'relu5')
        convolution2dLayer(3, 128, 'Padding', 'same', 'Name', 'conv6')
        reluLayer('Name', 'relu6')
        
        % Decoder (upsampling path)
        transposedConv2dLayer(2, 64, 'Stride', 2, 'Name', 'transconv1')
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'conv7')
        reluLayer('Name', 'relu7')
        
        transposedConv2dLayer(2, 32, 'Stride', 2, 'Name', 'transconv2')
        convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'conv8')
        reluLayer('Name', 'relu8')
        
        % FINAL LAYER: Output perturbation map (same size as input)
        % Initialize with small weights directly in constructor
        convolution2dLayer(1, inputSize(3), 'Padding', 'same', ...
            'Name', 'final_conv', ...
            'WeightsInitializer', @(sz) 0.001 * randn(sz), ...
            'BiasInitializer', 'zeros')
        
        tanhLayer('Name', 'tanh_out')  % Constrain output to [-1, 1]
        
        % Scaling layer: Multiply by small factor (e.g., 0.01)
        functionLayer(@(x) 0.01 * x, 'Name', 'scale_layer')
    ];
    
    lgraph = layerGraph(layers);
    fprintf('  Attacker network created with %d layers.\n', numel(layers));
end

% Create the attacker network
attackerLayers = createAttackerNetwork(config.imageSize);
attackerNet = dlnetwork(attackerLayers);

% 2.2 CREATE A SIMPLE DEFENDER NETWORK (For Testing)
fprintf('\n=== Creating Simple Defender Network (For Testing) ===\n');

%% ============================================
%% FIX: DEFENDER NETWORK WITH CORRECT OUTPUT SHAPE
%% ============================================
function lgraph = createSimpleDefender(inputSize)
    % Create defender with proper output [2, 1] for 2 classes
    layers = [
        imageInputLayer(inputSize, 'Name', 'def_input', 'Normalization', 'none')
        
        convolution2dLayer(3, 16, 'Padding', 'same', 'Name', 'def_conv1')
        reluLayer('Name', 'def_relu1')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'def_pool1')
        
        convolution2dLayer(3, 32, 'Padding', 'same', 'Name', 'def_conv2')
        reluLayer('Name', 'def_relu2')
        maxPooling2dLayer(2, 'Stride', 2, 'Name', 'def_pool2')
        
        convolution2dLayer(3, 64, 'Padding', 'same', 'Name', 'def_conv3')
        reluLayer('Name', 'def_relu3')
        globalAveragePooling2dLayer('Name', 'gap')  % Reduces to [1, 1, 64, N]
        
        fullyConnectedLayer(2, 'Name', 'def_fc')  % Outputs [2, N]
        
        % NO softmax layer - crossentropy will handle it
    ];
    
    lgraph = layerGraph(layers);
end

% Create the defender network
defenderLayers = createSimpleDefender(config.imageSize);
defenderNet = dlnetwork(defenderLayers);

% Set defender to evaluation mode (no learnable parameters to freeze in dlnetwork)
fprintf('\nNetworks initialized. Attacker parameters: %d\n', ...
        height(attackerNet.Learnables));

% Verify network output sizes
fprintf('\n=== Verifying Network Architectures ===\n');

% Test attacker network with a sample input
testInput = dlarray(randn([config.imageSize, 2], 'single'), 'SSCB');
testOutput = forward(attackerNet, testInput);
fprintf('Attacker Network Test:\n');
fprintf('  Input size: %s\n', mat2str(size(testInput)));
fprintf('  Output (perturbation) size: %s\n', mat2str(size(testOutput)));

% Test defender network
defenderOutput = forward(defenderNet, testInput);
fprintf('Defender Network Test:\n');
fprintf('  Input size: %s\n', mat2str(size(testInput)));
fprintf('  Output (scores) size: %s\n', mat2str(size(defenderOutput)));