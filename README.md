## Generative Image Denoising via Diffusion Models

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

**Project report here (editor)**: [https://it.overleaf.com/9158659657vkyntnqqtqts#d2e795](https://it.overleaf.com/9158659657vkyntnqqtqts#d2e795)

</br>

### Project Outline 

- [ ] Project introduction
- [ ] Dataset, available images and test-set construction
  - [ ] Dataset and avaiable images as a reference, to train the DDM
  - [ ] Introduce (parametric) non-gaussian noise for testing performances OOD
- [ ] Model construction
- [ ] Model training
- [ ] Recovering the Image Denoiser
- [ ] Performances over the test-set with different noises

</br> 
</br> 

### References

* Contour Detection and Hierarchical Image Segmentation, P. Arbelaez, M. Maire, C. Fowlkes and J. Malik. , IEEE TPAMI, Vol. 33, No. 5, pp. 898-916, May 2011.

* NTIRE 2017 Challenge on Single Image Super-Resolution: Dataset and Study, Agustsson, Eirikur and Timofte, Radu, The IEEE Conference on Computer Vision and Pattern Recognition (CVPR) Workshops.

* Dataset Drive Folder: [Here](https://drive.google.com/drive/folders/1Dwpz5f6EYz_LqreqvHNm03u2O6Hl1GTz?usp=drive_link)
