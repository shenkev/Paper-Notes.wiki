### [In-Place Activated BatchNorm for Memory-Optimized Training of DNNs](http://research.mapillary.com/img/publications/arxiv17.pdf)
* TL;DR your CNN's use too much memory, especially for semantic segmentation. You can reduce this memory by holding onto less stuff for the backwards pass. The authors modify batchnorm to do this.
  * up to 50% reduction in memory, ~1% increase in running time
* Related works:
  1. Memory checkpointing: only store tensors for backprop sparsely, do some redundant recomputations
  2. Use cheap representations of weights/gradient: binary weights
* We can illustrate the problem using conv block. Consider the end of one block $1$ extending into the next block $2$.
$$\text{Input:} z_1$$
$$x_2 = \text{Conv}(z_1; W_1)$$
$$y_2 = BN(x_2) $$
$$z_2 = \phi(y_2) $$
$$x_3 = \text{Conv}(z_2; W_2)$$
Here $BN$ is the batchnorm function, $\phi$ is the nonlinearity. Consider backpropagation to calculate the gradients of weights $W_1$.
$$\frac{dx_3}{dW_1} = \frac{dx_3}{dz_2}\frac{dz_2}{dy_2}\frac{dy_2}{dx_2}\frac{dx_2}{dW_1}$$
First we show that the $z$ values must be held in memory. For simplicity, let's treat the $\text{Conv}$ block as a FC layer.
$$\frac{dx}{dW_1} = \frac{d}{dW_1} (W_1 z_1) \sim z_1$$
Hence the $z$ values must be stored to calculate the gradients w.r.t. the weights at each layer.
Next consider the term $\frac{dz_2}{dy_2}$. If the activation is ReLU, we can either use $\text{sign}(y)$ or to be more memory efficient, reuse $z$:
$$\frac{dz_2}{dy_2} = \begin{Bmatrix}
0 & \text{if $z=0$} \\\\
1 & \text{otherwise}
\end{Bmatrix}$$
It's kind of inevitable that we'll store $z$. The real problem is when we have to store $x$ as well. Consider,
$$\frac{dy_2}{dx_2} = \frac{d}{dx_2} BN(x_2) = \frac{d}{dx_i} \left(\gamma \cdot \frac{x_i - \mu_B}{\sqrt{\sigma^2_B + \epsilon}} + \beta \right ) \sim \sigma_B$$
The problem is the derivative depends on $\sigma_B$ which depends on $x$. This can be solved by storing the variances but you still have the problem of trying to compute $\frac{dy_2}{d\gamma}$

* The solution is actually really simple: why don't we only store $x$ and recompute $z$? After all, the batchnorm and nonlinearity operations should be fast. The contribution from this paper is: let's store $z$ and recompute $x$ using the inverse of the batchnorm and nonlinearity functions.

<p align="center"><img src="https://github.com/shenkev/project-reflection/blob/master/checkpointing.png" width="450"></p>

<p align="center"><img src="https://github.com/shenkev/project-reflection/blob/master/inplace_bn.png" width="450"></p>

* They show 1-2\% speed up using their algo. versus checkpointing. But it's like 1\% slower rather than 2-3\% slower.

### [YOLO9000: Better, Faster, Stronger](https://arxiv.org/abs/1612.08242)
* This paper deals with object detection, the task of localizing the objects in an object and subsequently classifying them. They employ an array of tricks to get good performance.
  * The metric for detection is mean Average Precision (mAP)
  1. Intersection over Union (IoU) is computed for a proposal A and gt B: $\frac{A \bigcap B}{A \bigcup B}$
  2. If IoU > 50\% or in other words if they intersection by more than 2/3, it's a "hit" otherwise it's a failed detection
  3. Precision for a class c is calculated as $\frac{\text{True Positives}}{\text{True Positives $+$ False Positives}}$ where Positive = proposal made. True = is a hit.
  4. Some magic is done with the Precision-Recall curve to calculate mAP
* 9000+ object classes, real-time (60 FPS)
* The model is divided into 2 components: bounding box proposal [1] and classification [2].
* Does prediction on held-out classes by training on classification. Detection dataset gives model an idea of "objectness," classification allows further training of [2].
* The authors boast a trade-off between speed and performance. You can downsample input images to get more speed.

<p align="center"><img src="https://github.com/shenkev/project-reflection/blob/master/YOLOperformance.png" height="350"></p>

* One of the cooler parts of the paper is they introduce a class hierarchy for the classification. This allows them to generalise to new objects, even if they don't know how to predict a specific dog, algo. falls back on predicting dog. They make a word tree and compute conditional probabilities $P(\text{child class}|\text{parent class})$ using softmax operations over groups that make up children of parent class.
$$P(\text{Norfolk terrier}) = P(\text{Norfolk terrier}|\text{terrier}) * P(\text{terrier}|\text{hunting dog}) ... * P(\text{animal}|\text{object})$$

* This allows them to run detection on 9000 classes of Imagenet. Generalization works well for new animal classes and poorly for clothes/equipment (which isn't in the COCO detection set). This makes sense.

### [Fully Convolutional Networks for Semantic Segmentation](https://arxiv.org/abs/1411.4038)
* This paper deals with Semantic Segmentation which is the task of labelling each pixel in the image with its object class, hence effectively segmenting the image into different objects
* You can tell this is an OG paper because their main idea is to use only convolutions to do SS
  * it allows end-to-end training, ridding of some obsolete tricks: superpixels, proposals, refinement using Markov random fields, local classifiers
  * One advantage is that the input image can be arbitrary dimensions
  * The main trick is you want to use deep layer features for object info (cat) and shallow layer features for pixel-level info (boundary of cat)
* The main evaluation for SS is Intersection over Union (IU)
  * true positive / (true positive + false positive + false negative)
  * This equation is computed over all classes then averaged for the image
  * You want to penalize for predicting the class but it's not actually the class (false positive). Also not predicting the class but it's actually the class (false negative).

### [DeepLab: Semantic Image Segmentation with Deep Convolutional Nets, Atrous Convolution, and Fully Connected CRFs](https://arxiv.org/abs/1606.00915)
* This paper introduces 3 tricks for semantic segmentation
1. [Dilated convolution](http://www.inference.vc/dilated-convolutions-and-kronecker-factorisation/) (also known as atrous convolution) which allows you to grow your receptive field more quickly than vanilla conv.
<p align="center"><img src="https://github.com/shenkev/project-reflection/blob/master/dilated_conv.PNG" height="250"></p>
* The main idea is you do a 3x3 convolution at the red pixels (red dots in a), then another 3x3 convolution but the points you compute from are dilated from each other (red dots in b). Now you have a 7x7 receptive field instead of 5x5 as you usually would with normal convs. Then you do another 3x3 conv but the points are even further apart (red dots in c) so your receptive field is 16. The pattern is you increase the distance between parts as 2^n and the receptive field grows exponentially as well.

Another motivation for dilated convolution: you don't have holes in your feature map.
<p align="center"><img src="https://github.com/shenkev/project-reflection/blob/master/dilated_conv2.PNG" height="300"></p>
The top pipeline uses regular convolution with downsampling (pooling) and upsampling (deconvolution) and gets holes in the output feature map. The bottom pipeline uses dilated convolution and gets a proper feature map without holes.
2. Putting multiple dilated convolutions with different dilation rates (2^n versus 3^n versus 4^n) in parallel to capture objects of different sizes in the image.
<p align="center"><img src="https://github.com/shenkev/project-reflection/blob/master/dilated_conv_parallel.PNG" height="250"></p>

3. Plop a Conditional Random Field on top of the CNN to get finer pixel detail. The graphical model conditions on predictions of the CNN. It's one node per pixel.
* They claim the increased location invariance and large receptive fields of top-level features only allows segmentation of smooth regions but objects have sharp lines and corners
<p align="center"><img src="https://github.com/shenkev/project-reflection/blob/master/dilated_conv_crf.PNG" height="150"></p>

> Traditionally, conditional random fields (CRFs) have been employed to smooth noisy segmentation maps [23], [31]. Typically these models couple neighboring nodes, favoring same-label assignments to spatially proximal pixels. Qualitatively, the primary function of these short-range CRFs is to clean up the spurious predictions of weak classifiers built on top of local hand-engineered features.

* tbh the CRF only provides a marginal improvement overall, it makes things more "sharp" (harder decision policy0

### [Deformable Convolutional Networks](https://arxiv.org/abs/1703.06211)
* The basic idea of this paper is to give the convolution and pooling layers the ability to model different orientations and scales of objects in images. They do this by making the shape of the convolution filter learnable. An important distinction needs to be made:
  * The model **has the capacity** to learn different orientations (without redundant filters)
  * The model **will learn** different orientations (without data augmentation and rotating the images)
* Papers usually solve the former, which is impressive nonetheless but their motivation hints at solving the latter which is simply not true
<p align="center"><img src="https://github.com/shenkev/project-reflection/blob/master/deform_conv.PNG" height="150"></p>
Usually a single convolution computation samples from a 3x3 square. Now we can compute offsets so that a single computation takes values from arbitrary points.

* It wouldn't be very useful if the offsets were fixed (independent of the input) because then we'd get back a rotated filter or a dilated convolution. The offsets are actually computed from the input using a convolution.
<p align="center"><img src="https://github.com/shenkev/project-reflection/blob/master/deform_conv_mod.PNG" height="350"></p>

* They want to work with real values for the offsets to make everything differentiable. Therefore, they use interpolation. E.g. if offset = 0.25 then you use $0.25 \cdot x\(0\) + 0.75 \cdot x\(1\)$ where $x$ are the input values at a certain position.
* The authors report moderate improvements over previous SotA on detection and segmentation although it's kind of weird they didn't explicitly evaluate the model's ability to model rotations.

### [Dynamic Routing Between Capsules](https://arxiv.org/abs/1710.09829)
* The goal of capsules is to add equivariance (rotational, color, etc.) to deep learning models
* The main idea of capsules is to represent a neuron using a vectored value instead of a scalar value. Each capsule represents an object. The dimensions of the vector represent what Hinton calls "instantiation parameters" of the object which are essentially the aesthetic properties: pose, deformation hue, texture, etc. The magnitude of the vector represents whether the object is present. The number of dimensions of the vector increases with layers since higher layers represent higher level objects.
* There is an assumed hierarchy of objects represented by capsules. At lower levels, capsules represent low level objects such as nose, eyes, mouth. A higher level capsule would represent a face.
* If a higher level capsule turns on, then the evidence from the lower level capsules must be consistent. E.g. A horizontal mouth and diagonal nose does not make a face. If evidence is not consistent, the higher capsule has been pruned as a hypothesis. This is the essence of the algorithm.

The forward pass is described below for two neurons $i$ in layer $L$ and $j$ in layer $L+1$.
$$u_i: \text{output of the capsule $i$ below}$$
$$\hat u_{j|i}: \text{prediction vector (predicted instantiation of object $j$)}$$
$$c_{ij}: \text{coupling coefficient}$$
$$b_{ij}: \text{unnormalized coupling coefficient}$$
$$s_j : \text{weighted instantiation of object $j$}$$
$$v_j : \text{output of capsule $j$}$$
$$W_{ij}: \text{weights of the neural network, learned by backpropagation as usual}$$

* The idea is that here is an outer loop learning parameters $W_{ij}$ which make proposals of higher level objects based on lower level objects (e.g. $W_{ij}$ tells you how to propose 45 degree tilted mouth given two 45 degree tilted parallel lines). There is also an inner loop checking to see if the learned proposals are consistent (if two lines say a mouth is 90 degrees tilted and two other lines say the same mouth is 50 degrees tilted...).
* $\hat u_{j|i} = W_{ij} u_i$ is capsule $i$'s proposed state of capsule $j$ and is fixed during the inner loop

The inner loop consists of the following:
$$c_{ij} = \frac{e^{b_{ij}}}{\sum_k e^{b_{ik}}}$$
$$s_j = \sum_i c_{ij} \hat u_{j|i}$$
$$v_j = \frac{||s_j||^2}{1+||s_j||^2} (\frac{s_j}{||s_j||})$$
$$a_{ij} = v_j \cdot \hat u_{j|i}$$
$$b_{ij} = b_{ij} + a_{ij}$$

1. quite simply: each capsule in the lower layer gets a limited amount of voting power in a democratic process to decide which objects exist in the next layer. $c_{ij}$ is the amount of "votes" capsule $i$ devotes to its proposal of capsule $j$. Naturally this is computed by considering all other capsules $k$ that $i$ can contribute to in the next layer.
2. capsule $j$ receives a ballot of votes from capsules of the lower layer, and averages them.
3. capsule $j$ is passed through a regularized sigmoid type of thing. The function $\frac{x^2}{1+x^2}$ has the idea of a sigmoid. Essentially when $s_j$ is large, it's regularized to length one. When it's small, it keeps it's small magnitude.
4. by dotting the community proposal $v_j$ against individual proposals $\hat u_{j|i}$, we see how well each lower capsule's proposal (eyes at 30 degrees) agrees with the community (eyes at 70 degrees). If there is good agreement between community and individual, the individual is sucked into voting for this object proposal by driving $b_{ij}$ up.
5. The algorithm is repeated until convergence in an inner loop.

* the final layer contains N capsules where N is the number of classification classes. The magnitude of each capsule represents the probability of that class existing in the image.
* in the CNN framework, the routing between two capsule layers requires $[vec1 \cdot vec2]\cdot [chan1 \cdot chan2]
 \cdot [k \cdot k]$ weights where $vec$, $chan$, $k$ are the capsule dimension, number of channels, and filter size of the layers. This is typically on the order of $10^6$.
* The authors showed moderate robustness to affine transformations despite not training on data with affine transormations (why?)
* Also moderate improvements over CNN on overlapping digits
* The problem is always, given the capacity to model equivariance, why would the model learn it?
  * e.g. why wouldn't two images with different hue use 2 capsules? Answer: regularization (but how would you make sure the model takes the simplest solution possible?)
  * they demonstrate equivariance by reconstructing the original image from the last layer of capsules. They also train on this reconstruction loss to make sure capsules learn instantiation parameters