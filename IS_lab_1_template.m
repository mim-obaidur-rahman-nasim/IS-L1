% Classification using perceptron

% Reading apple images
A1=imread('apple_04.jpg');
A2=imread('apple_05.jpg');
A3=imread('apple_06.jpg');
A4=imread('apple_07.jpg');
A5=imread('apple_11.jpg');
A6=imread('apple_12.jpg');
A7=imread('apple_13.jpg');
A8=imread('apple_17.jpg');
A9=imread('apple_19.jpg');

% Reading pears images
P1=imread('pear_01.jpg');
P2=imread('pear_02.jpg');
P3=imread('pear_03.jpg');
P4=imread('pear_09.jpg');

% Calculate for each image, colour and roundness
% Apples
hsv_value_A1=spalva_color(A1); metric_A1=apvalumas_roundness(A1);
hsv_value_A2=spalva_color(A2); metric_A2=apvalumas_roundness(A2);
hsv_value_A3=spalva_color(A3); metric_A3=apvalumas_roundness(A3);
hsv_value_A4=spalva_color(A4); metric_A4=apvalumas_roundness(A4);
hsv_value_A5=spalva_color(A5); metric_A5=apvalumas_roundness(A5);
hsv_value_A6=spalva_color(A6); metric_A6=apvalumas_roundness(A6);
hsv_value_A7=spalva_color(A7); metric_A7=apvalumas_roundness(A7);
hsv_value_A8=spalva_color(A8); metric_A8=apvalumas_roundness(A8);
hsv_value_A9=spalva_color(A9); metric_A9=apvalumas_roundness(A9);

% Pears
hsv_value_P1=spalva_color(P1); metric_P1=apvalumas_roundness(P1);
hsv_value_P2=spalva_color(P2); metric_P2=apvalumas_roundness(P2);
hsv_value_P3=spalva_color(P3); metric_P3=apvalumas_roundness(P3);
hsv_value_P4=spalva_color(P4); metric_P4=apvalumas_roundness(P4);

% Selecting features(color, roundness, 3 apples and 2 pears)
%A1,A2,A3,P1,P2
x1=[hsv_value_A1 hsv_value_A2 hsv_value_A3 hsv_value_P1 hsv_value_P2];
x2=[metric_A1   metric_A2   metric_A3   metric_P1   metric_P2];

% Estimated features are stored in matrix P:
P=[x1;x2];

% Desired output vector
T=[1 1 1 -1 -1];

%% train single perceptron with two inputs and one output

% generate random initial values of w1, w2 and b
w1 = randn(1);
w2 = randn(1);
b = randn(1);

eta = 0.1; % learning rate

% ----- FIRST PASS (v1...v5) -----

% calculate weighted sum with randomly generated parameters
v1 = x1(1)*w1 + x2(1)*w2 + b;
if v1 > 0
	y = 1;
else
	y = -1;
end
e1 = T(1) - y;

v2 = x1(2)*w1 + x2(2)*w2 + b;
if v2 > 0
	y = 1;
else
	y = -1;
end
e2 = T(2) - y;

v3 = x1(3)*w1 + x2(3)*w2 + b;
if v3 > 0
	y = 1;
else
	y = -1;
end
e3 = T(3) - y;

v4 = x1(4)*w1 + x2(4)*w2 + b;
if v4 > 0
	y = 1;
else
	y = -1;
end
e4 = T(4) - y;

v5 = x1(5)*w1 + x2(5)*w2 + b;
if v5 > 0
	y = 1;
else
	y = -1;
end
e5 = T(5) - y;

% total error
e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);

%% ----------- TRAINING LOOP -------------

while e ~= 0  % executes while the total error is not 0
    
    % Loop through all 5 training samples
    for n = 1:5
        v = P(1,n)*w1 + P(2,n)*w2 + b;
        
        if v > 0
            y = 1;
        else
            y = -1;
        end
        
        e_n = T(n) - y;
        
        % Update weights
        w1 = w1 + eta * e_n * P(1,n);
        w2 = w2 + eta * e_n * P(2,n);
        b  = b  + eta * e_n;
    end
    
    % Recalculate errors
    v1 = x1(1)*w1 + x2(1)*w2 + b;
    y1 = 1*(v1>0) + -1*(v1<=0);
    e1 = T(1)-y1;

    v2 = x1(2)*w1 + x2(2)*w2 + b;
    y2 = 1*(v2>0) + -1*(v2<=0);
    e2 = T(2)-y2;

    v3 = x1(3)*w1 + x2(3)*w2 + b;
    y3 = 1*(v3>0) + -1*(v3<=0);
    e3 = T(3)-y3;

    v4 = x1(4)*w1 + x2(4)*w2 + b;
    y4 = 1*(v4>0) + -1*(v4<=0);
    e4 = T(4)-y4;

    v5 = x1(5)*w1 + x2(5)*w2 + b;
    y5 = 1*(v5>0) + -1*(v5<=0);
    e5 = T(5)-y5;

    % calculate the total error
    e = abs(e1) + abs(e2) + abs(e3) + abs(e4) + abs(e5);
end

disp("Training complete")
disp(w1)
disp(w2)
disp(b)
