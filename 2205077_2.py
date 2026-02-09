import numpy as np
import matplotlib.pyplot as plt
from imageio import imread

# =====================================================
# Continuous Image Class
# =====================================================
class ContinuousImage:
    """
    Represents an image as a continuous 2D signal.
    """

    def __init__(self, image_path):
        self.image = imread(image_path, mode='L')
        self.image = self.image / np.max(self.image)

        # Define continuous spatial axes
        self.x = np.linspace(-1, 1, self.image.shape[1])
        self.y = np.linspace(-1, 1, self.image.shape[0])

    def show(self, title="Image"):
        plt.imshow(self.image, cmap='gray')
        plt.title(title)
        plt.axis('off')
        plt.show()


# =====================================================
# 2D Continuous Fourier Transform Class
# =====================================================
class CFT2D:
    """
    Computes 2D Continuous Fourier Transform
    using separability and numerical integration.
    """

    def __init__(self, image_obj:ContinuousImage):
        self.I = image_obj.image
        self.x = image_obj.x
        self.y = image_obj.y

    def compute_cft(self):
        """
        Compute real and imaginary parts of 2D CFT.
        """

        columns=self.I.shape[1]
        rows=self.I.shape[0]

        real_CFT=np.zeros((rows,columns))
        imaginary_CFT=np.zeros((rows,columns))

        broadcasted_X,broadcasted_Y=np.meshgrid(self.x,self.y)

        u=np.linspace(-1,1,columns)
        v=np.linspace(-1,1,rows)

        for i,freq_v in enumerate(v):
            for j,freq_u in enumerate(u):
                realIntegrand=self.I*np.cos(2*np.pi*((freq_u*broadcasted_X)+(freq_v*broadcasted_Y)))
                imagIntegrand=-self.I*(np.sin(2*np.pi*((freq_u*broadcasted_X)+(freq_v*broadcasted_Y))))

                real_CFT[i,j]=np.trapezoid(np.trapezoid(realIntegrand,self.x,axis=1),self.y)
                imaginary_CFT[i,j]=np.trapezoid(np.trapezoid(imagIntegrand,self.x,axis=1),self.y)

        return real_CFT,imaginary_CFT        

        pass

    def plot_magnitude(self):
        """
        Plot log-scaled magnitude spectrum.
        """
        real_part,imaginary_part=self.compute_cft()
        magnitude=np.sqrt(real_part**2+imaginary_part**2)
        logscaled=np.log(1+magnitude)

        plt.imshow(logscaled,cmap='inferno')
        plt.title("2DImage CFT Spectrum(Log Scaled Magnitude)")
        plt.xlabel("Frequency u")
        plt.ylabel("Frequency v")
        plt.show()

        
        pass


# =====================================================
# Frequency Filtering
# =====================================================
class FrequencyFilter:
    def low_pass(self, real, imag, cutoff):
        rows, cols = real.shape
        cx, cy = rows//2, cols//2

        for i in range(rows):
            for j in range(cols):
                if np.sqrt((i-cx)**2 + (j-cy)**2) > cutoff:
                    real[i,j] = 0
                    imag[i,j] = 0
        return real, imag

# =====================================================
# Inverse 2D Continuous Fourier Transform
# =====================================================
class InverseCFT2D:
    """
    Reconstructs image from 2D frequency spectrum.
    """

    def __init__(self, real, imag, x, y):
        self.real=real 
        self.imag = imag
        self.x = x
        self.y = y

    def reconstruct(self):
        """
        Perform inverse 2D CFT using numerical integration.
        """

        columns=self.real.shape[1]
        rows=self.real.shape[0]

        reconstructedImage=np.zeros((rows,columns))
        u=np.linspace(-1,1,columns)
        v=np.linspace(-1,1,rows)
        broadcasted_U,broadcasted_V=np.meshgrid(u,v)

        for i,y in enumerate(self.y):
            for j,x in enumerate(self.x):
                realCosterm=self.real*np.cos(2*np.pi*((broadcasted_U*x)+(broadcasted_V*y)))
                imagSinterm=self.imag*np.sin(2*np.pi*((broadcasted_U*x)+(broadcasted_V*y)))

                reconstructedImage[i,j]=np.trapezoid(np.trapezoid(realCosterm-imagSinterm,u,axis=1),v)

        return reconstructedImage
            
        pass


# =====================================================
# Main Execution (Task 2)
# =====================================================
img = ContinuousImage("noisy_image.png")
img.show("Original Image")

cft2d = CFT2D(img)
real, imag = cft2d.compute_cft()
cft2d.plot_magnitude()

filt = FrequencyFilter()
real_f, imag_f = filt.low_pass(real, imag, cutoff=40)

icft2d = InverseCFT2D(real_f, imag_f, img.x, img.y)
denoised = icft2d.reconstruct()

plt.imshow(denoised, cmap='gray')
plt.title("Reconstructed (Denoised) Image")
plt.axis('off')
plt.show()
