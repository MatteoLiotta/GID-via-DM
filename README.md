## Generative Image Denoising via Diffusion Models



</br> 

<table>
  <tr>
  <td bgcolor="#f6f8fa">
    <h3>Project Abstract</h3>
    Generative model for image denoising, with Gaussian Noise model and RGB paper extension. The project starts from the classical theory about the generative purposes of diffusion models, noise injection and reverse process, to extend it's purpose to the specific case of noise reduction on real world noisy images.    
    <br><br>
    Despite the classical conditioning to both <b>clear</b> and <b>noisy</b> image, in this case we can only condition to the noisy image to then reconstruct the clear correspondent cleared image. Different kind of noise considered.
    <br><br>
    We extended the original code so to handle colored (RGB) images and real world instances, assuming an underlying gaussian curruption process.
    <br><br>
    </td>
  </tr>
</table>

</br>


### Project Overview

Image denoising is a fundamental task in image processing and computer vision. The aiming is to remove the noise out of a real world image. We consider the problem in a generative manner, where underlying assumption is **we're observing the noisy realization** of a **process** which has corrupted our image.

Consequently, any *real world image* (*footnotesize e.g. a 35mm shooted picture*) is a good input candidate for this problem; the target is to start from a noisy image and be able to reconstruct the (assumed) unknown clean original.

</br>
</br>

<p align="center">
  <img src="Testing%20(result)/Testing%20resultBW/kodim21_noisy.png" width="300">
  &nbsp;&nbsp;&nbsp;&nbsp;&nbsp;&nbsp;
  <img src="Testing/KodakBN/kodim21.png" width="300">
  </br>
  <sub><b>Figure.</b> The noisy image and the real original we assume to exists in our process.
</p>

</br>
</br> 

Given a real image $x_0$, we assume to be working with only $y$, the noisy image out of the original.

$$y \gets NoiseModel(x_0; z,\theta )$$

However, the underlying noise model is **unknown**. We can try to learn specific cases, as the *gaussian Noise Model*:

$$y=NoiseModel(x_0; z, \theta) = x_0 + \sigma_t z,\quad z\sim N(0, I)$$

</br> 
</br> 


#### Model (U-Net)

The model $f$ is a **U-Net** architecture, which takes as input the noisy image at step *t* and outputs the **extimate** of the **original image**:

$$f(x_{t+1}, t+1; \theta) \approx \mathbf{E}[x_0 | x_{t+1}]$$

<p align="center">
  <img src="Slides/images/Model_transparent.png" width="1000">
  <br>
  <sub><b>Figure.</b> Simple visualization of the model used, a U-Net with attention.</sub>
</p>

</br> 
</br> 

We used a **U-Net** with:

* 4x2 downsampling blocks.
* 4x2 upsampling blocks.
* Skip connections between corresponding blocks.
* (self) Attention in bottleneck node
* Alongside channel progression, we include time embedding.


</br> 
</br> 

#### Results and visualizations

By using the Diffusion Model theory and by following the Paper Derivation, we implemented the image denoising network, specialized over Gaussian Noise onto images. By modifying also the network to be able to react to **RBG** images, we also trained it over colored, noisy instances, obtaining visually appealing results.

</br> 

In the following table, some examples of results out of the model denoiser in the B/W case.

<table align="center">
  <tr>
    <th align="center">Original</th>
    <th align="center">Noise σ=50</th>
    <th align="center"><code>Sample</code></th>
  </tr>
  <tr>
    <td><img src="Testing/KodakBN/kodim08.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultBW/kodim08_noisy.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultBW/kodim08_denoised.png" width="250"></td>
  </tr>
  <tr>
    <td><img src="Testing/KodakBN/kodim01.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultBW/kodim01_noisy.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultBW/kodim01_denoised.png" width="250"></td>
  </tr>
  <tr>
    <td><img src="Testing/KodakBN/kodim06.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultBW/kodim06_noisy.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultBW/kodim06_denoised.png" width="250"></td>
  </tr>
</table>

</br> 

In the following table, some examples of results out of the model denoiser in the RGB case.

<table align="center">
  <tr>
    <th align="center">Original</th>
    <th align="center">Noise σ=50</th>
    <th align="center"><code>Sample</code></th>
  </tr>
  <tr>
    <td><img src="Testing/Kodak/kodim08.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultRGB/kodim08_noisy_RGB.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultRGB/kodim08_denoised_RGB.png" width="250"></td>
  </tr>
  <tr>
    <td><img src="Testing/Kodak/kodim01.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultRGB/kodim01_noisy_RGB.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultRGB/kodim01_denoised_RGB.png" width="250"></td>
  </tr>
  <tr>
    <td><img src="Testing/Kodak/kodim06.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultRGB/kodim06_noisy_RGB.png" width="250"></td>
    <td><img src="Testing%20(result)/Testing%20resultRGB/kodim06_denoised_RGB.png" width="250"></td>
  </tr>
</table>

</br> 

Notice that the model is a function which accepts the tuple of both noisy image and $t$ step of noise. If not provided, as theory suggests, the model **assumes** image being the noise realization out of $T$ forward steps. Therefore, by allowing for this specific input we can **choose** the amount of noise we expect/want to be removed by simulating a decided-by-us length of the process. This fits the real world image final case, where, in fact, we can expect lower noise level. In the following table, an example examples of results over a real world (personal) image. 

<table align="center">
  <tr>
    <th align="center">Original</th>
    <th align="center">Noise t=10</th>
    <th align="center">Noise t=20</th>
    <th align="center">Noise t=30</th>
  </tr>
  <tr>
    <td align="center">
      <img src="Testing%20(result)/Testing%20resultRW/IMM009_rotated.JPG" width="200">
    </td>
    <td align="center">
      <img src="Testing%20(result)/Testing%20resultRW/IMM009_resized_denoised_RGB_10_rotated.png" width="200">
    </td>
    <td align="center">
      <img src="Testing%20(result)/Testing%20resultRW/IMM009_resized_denoised_RGB_20_rotated.png" width="200">
    </td>
    <td align="center">
      <img src="Testing%20(result)/Testing%20resultRW/IMM009_resized_denoised_RGB_30_rotated.png" width="200">
    </td>
  </tr>
</table>


</br> 
</br> 

### Project Structure

```text
.
├── scripts/
│   ├── inference.py          # Runs inference using the trained diffusion model
│   ├── train.py              # Trains the diffusion model
│   └── requirements.txt      # Python dependencies required to run the project
│
├── src/
│   ├── __init__.py            # Initializes the source package
│   ├── dataset.py             # Handles dataset loading and preprocessing
│   ├── diffusion.py           # Implements the diffusion and denoising process
│   ├── model.py               # Defines the neural network architecture
│   ├── noise_scheduler.py     # Defines the noise schedule used during diffusion
│   └── utils.py               # Utility functions shared across the project
│
└── README.md                  # Project documentation and usage instructions
```

</br> 
</br> 

### References

* Contour Detection and Hierarchical Image Segmentation, P. Arbelaez, M. Maire, C. Fowlkes and J. Malik. , IEEE TPAMI, Vol. 33, No. 5, pp. 898-916, May 2011.

* NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study, Agustsson, Eirikur and Timofte, Radu, The IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops.
