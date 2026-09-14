## Generative Image Denoising via Diffusion Models

Generative model for image denoising, with Gaussian Noise model and RGB paper extension.


</br> 

<table>
  <tr>
  <td bgcolor="#f6f8fa">
    <h3>Project Abstract</h3>
    The project starts from the classical theory about the generative purposes of diffusion models ( noise injection + reverse process ) to extend it's purpose to the specific case of noise reduction on real world noisy images.    
    <br><br>
    Despite the classical conditioning to both <b>clear</b> and <b>noisy</b> image, in this case we can only condition to the noisy image to then reconstruct the clear correspondent cleared image. Different kind of noise considered.
    <br><br>
    </td>
  </tr>
</table>

</br>

### Project Outline 

Image denoising is a fundamental task in image processing and computer vision. The aiming is to remove the noise out of a real world image. We consider the problem in a generative manner, where underlying assumption is **we're observing the noisy realization** of a **process** which has corrupted our image.

Consequently, any *real world image* (*footnotesize e.g. a 35mm shooted picture*) is a good input candidate for this problem.


</br> 
</br> 

---

### Project Structure

```text
.
├── scripts/
│   └── inference.py
│   └── train.py
├── src/
│   └── __init__.py
│   └── dataset.py
│   └── diffusion.py
│   └── model.py
│   └── noise_scheduler.py
│   └── utils.py
├── README.md
└── requirements.txt
```

---

### References

* Contour Detection and Hierarchical Image Segmentation, P. Arbelaez, M. Maire, C. Fowlkes and J. Malik. , IEEE TPAMI, Vol. 33, No. 5, pp. 898-916, May 2011.

* NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study, Agustsson, Eirikur and Timofte, Radu, The IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops.
