I think I understand about 20% of what you've output.

>A dot product of two n-vectors is a scalar. That's one neuron, not one layer.
You're right I was being sloppy. So we have:
Linear layer: dot product between two n-vectors, then sum all pairwise multiplies -> 1-vector
Bias (as part of a Neuron): also add 1-vector bias -> 1-vector
Activation layer (as part of a Neuron): -> 1-vector

>So the vector design needs an op you haven't accounted for: stack/concat (32 scalar children → one [32] parent)
I see, so you're saying once we have our say 32 Neurons in the first layer, each produces a 1-vector, and we need to stack/concat them into a 32-vector.

>And here's the fun part: if you try to avoid that op by making the layer a single n-ary node that takes [x, w_0, …, w_31] and directly produces
>[32], you have just written a matmul.
wow. I just did it out on paper. you are correct. so you have:

1 x 784 matrix of pixel values @ 784 x 32 matrix of 784 weight parameters for the 32 Neurons -> 1 x 32 matrix
So yeah fuck the stack/concat idea, this is way better.

Furthermore I finally understand batching now! if we instead extend the 1 x 784 matrix to n x 784, we can feed n images into the layer at the same time and get an n x 32 matrix. This also feels "better" for updating weights, in the sense that we'll probably end up doing fewer updates that are more "representative" (net direction in vector space accounts for many images). I suppose your n needs to be chosen with some care: too big an n might deprive the model of learning in between images it otherwise would've. Is this the right idea with batching?

[
  w_neuron_1_weight_1, w_neuron_1_weight_2, ..., w_neuron_1_weight_784
  w_neuron_2_weight_1, w_neuron_2_weight_2, ..., w_neuron_2_weight_784
  ...
  w_neuron_32_weight_1, w_neuron_32_weight_2, ..., w_neuron_32_weight_784
]

@

[
  x_image_1_pixel_1,      x_image_2_pixel_1,            x_image_n_pixel_1,
  x_image_1_pixel_2,      x_image_2_pixel_2,            x_image_n_pixel_2,
  ...                     ...                   ...     ...
  x_image_1_pixel_784,    x_image_2_pixel_784,          x_image_n_pixel_784,
]

=

[
  w_neuron_1_weight_1 * x_image_1_pixel_1 + w_neuron_1_weight_2 * x_image_1_pixel_2 + ... + w_neuron_1_weight_784 * x_image_1_pixel_784       w_neuron_1_weight_1 * x_image_2_pixel_1 + w_neuron_1_weight_2 * x_image_2_pixel_2 + ... + w_neuron_1_weight_784 * x_image_2_pixel_784       ...   w_neuron_1_weight_1 * x_image_n_pixel_1 + w_neuron_1_weight_2 * x_image_n_pixel_2 + ... + w_neuron_1_weight_784 * x_image_n_pixel_784
  w_neuron_2_weight_1 * x_image_1_pixel_1 + w_neuron_2_weight_2 * x_image_1_pixel_2 + ... + w_neuron_2_weight_784 * x_image_1_pixel_784       w_neuron_2_weight_1 * x_image_2_pixel_1 + w_neuron_2_weight_2 * x_image_2_pixel_2 + ... + w_neuron_2_weight_784 * x_image_2_pixel_784       ...   w_neuron_2_weight_1 * x_image_n_pixel_1 + w_neuron_2_weight_2 * x_image_n_pixel_2 + ... + w_neuron_2_weight_784 * x_image_n_pixel_784
  ...                                                                                                                                         ...                                                                                                                                         ...   ...
  w_neuron_32_weight_1 * x_image_1_pixel_1 + w_neuron_32_weight_2 * x_image_1_pixel_2 + ... + w_neuron_32_weight_784 * x_image_1_pixel_784    w_neuron_32_weight_1 * x_image_2_pixel_1 + w_neuron_32_weight_2 * x_image_2_pixel_2 + ... + w_neuron_32_weight_784 * x_image_2_pixel_784    ...   w_neuron_32_weight_1 * x_image_32_pixel_1 + w_neuron_32_weight_2 * x_image_32_pixel_2 + ... + w_neuron_32_weight_784 * x_image_32_pixel_784
]

Need to remember to add a bias matrix.

I understand that these matrices can pass through an activation if needed, and then i'll need to check shape constraints for the functions like softmax that do further transformation.

## backward scheme

I understand child.gradient always has exactly the same shape as child.data. this follows trivially from the idea that each `Value` carries one `.data` and one `.gradient`.

Let me see if I can do this for my mnist neural network.

### Loss

#### Gradient matrix

[1.0]
1x1 matrix

### Cross Entropy

Distribution: 10x1 matrix:
[
    1.0,
    0.0,
    ...
    0.0
]

Predicted distribution: 1x10 matrix:
[0.1, 0.1, ..., 0.1]

Distribution + epsilon: 10x1 matrix:
[
    1.0,
    0.0,
    ...
    0.0
]

+

[
    epsilon,
    epsilon,
    ...,
    epsilon
]

Predicted distribution + epsilon: 1x10 matrix:
[0.1, 0.1, ..., 0.1] + [epsilon, epsilon, ..., epsilon]

Log_2(Predicted distribution + epsilon): 1x10 matrix:
[log_2(0.1 + epsilon), log_2(0.1 + epsilon), ..., log_2(0.1 + epsilon)]

Distribution + epsilon * Log_2(Predicted distribution + epsilon): 1x1 matrix:

[
    1.0 + epsilon,
    0.0 + epsilon,
    ...
    0.0 + epsilon
]

@

[log_2(0.1 + epsilon), log_2(0.1 + epsilon), ..., log_2(0.1 + epsilon)]

[
  -( (1.0 + epsilon) * (log_2(0.1 + epsilon)) + (0.0 + epsilon) * (log_2(0.1 + epsilon)) + ... + (0.0 + epsilon) * (log_2(0.1 + epsilon)) )
]

#### Gradient matrices going backwards

Gradient matrices always starts 0 initialized

**negation**

- `-` is implemented as * -1, local derivative is just [-1.0], so we do child.gradient += local_derivative * node.gradient
= [0 += -1.0 * 1.0] = [-1.0]
i'm discarding the matrix for -1. it's essentially a constant.

**PLUS**

- `PLUS` has 10 terms, again also 0 initialized
- local derivatives are all 1.0, and we do child.gradient += local_derivative * node.gradient, so each value is 0 += 1.0 * -1.0 = -1.0
= [-1.0, -1.0, ..., -1.0]

**MULTIPLY**

- there are 10 `MULTIPLY`s, each with 2 terms.
- looking at the first term we have `(1.0 + epsilon) * (log_2(0.1 + epsilon))`
- so we have local derivatives [log_2(0.1 + epsilon), 1.0 + epsilon]
- we do child.gradient += local_derivative * node.gradient, so the first term has:

[
    0 += log_2(0.1 + epsilon) * -1.0
    0 += 1.0 + epsilon * -1.0
]

= [
  -log_2(0.1 + epsilon)
  -1.0 + epsilon
]

- the second `MULTIPLY` has `(0.0 + epsilon) * (log_2(0.1 + epsilon))`
- so we have local derivatives [log_2(0.1 + epsilon), 0.0 + epsilon]
- so we get gradient matrix

[
  -log_2(0.1 + epsilon)
  -0.0 + epsilon
]

for my example numbers this is the same for each. so all in all we have

[
  -log_2(0.1 + epsilon),   -log_2(0.1 + epsilon), ... -log_2(0.1 + epsilon)
  -1.0 + epsilon,          -0.0 + epsilon,        ... -0.0 + epsilon  
]

Each column corresponds to one MULTIPLY
First row is first child of MULTIPLY, second row is second child of MULTIPLY

**MULTIPLY children**

- the first term is always `distribution + epsilon`
- local derivatives are all 1.0, and we do child.gradient += local_derivative * node.gradient.
- this means we just pass through gradient matrix:

[
  -log_2(0.1 + epsilon), -1.0 + epsilon
]

- the second term is always `log_2(predicted distribution + epsilon)`
- local derivative of log_2(predicted distribution + epsilon) is `1 / ((predicted distribution + epsilon) * log_e(2))`
- i'm discarding the matrix for the 2 in log base 2
- so we get gradient matrix:

[
  predicted distribution + epsilon
]
