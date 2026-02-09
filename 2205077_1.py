import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# Abstract Base Class for Continuous-Time Signals
# =====================================================
class ContinuousSignal:
    """
    Abstract base class for all continuous-time signals.
    Every signal must be defined over a time axis t.
    """

    def __init__(self, t):
        self.t = t

    def values(self):
        """
        Returns the signal values evaluated over time axis t.
        Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement this method.")

    def plot(self, title="Signal"):
        """
        Plot the signal in the time domain.
        """
        plt.plot(self.t, self.values())
        plt.xlabel("Time (t)")
        plt.ylabel("Amplitude")
        plt.title(title)
        plt.grid(True)
        plt.show()


# =====================================================
# Signal Generator Class
# =====================================================
class SignalGenerator(ContinuousSignal):
    """
    Generates various continuous-time signals.
    Each method returns a numpy array of signal samples.
    """

    def sine(self, amplitude, frequency):
        """Generate a sine wave."""

        SineSginal=amplitude*np.sin(2*np.pi*frequency*self.t)
        return SineSginal
        pass

    def cosine(self, amplitude, frequency):
        """Generate a cosine wave."""

        CosineSignal=amplitude*np.cos(2*np.pi*frequency*self.t)
        return CosineSignal
        pass

    def square(self, amplitude, frequency):
        """Generate a square wave using sign of sine."""

        SquareSignal=amplitude*np.sign(np.sin(2*np.pi*frequency*self.t))
        return SquareSignal
        pass

    def sawtooth(self, amplitude, frequency):
        """Generate a sawtooth wave."""

        SawtoothSignal=amplitude*(2*(frequency*self.t-np.floor(.5+frequency*self.t)))
        return SawtoothSignal
        pass

    def triangle(self, amplitude, frequency):
        """Generate a triangle wave."""

        TriangleSignal=amplitude*(2/np.pi)*np.arcsin(np.sin(2*np.pi*frequency*self.t))
        return TriangleSignal
        pass

    def cubic(self, coefficient):
        """Generate a cubic polynomial signal."""

        CubicSignal=coefficient*self.t**3
        return CubicSignal
        pass

    def parabolic(self, coefficient):
        """Generate a parabolic signal."""

        ParablolicSignal=coefficient*self.t**2
        return ParablolicSignal
        pass

    def rectangular(self, width):
        """Generate a rectangular window centered at t=0."""

        RecTangularSignal=np.where(np.abs(self.t)<=width/2,1,0)
        return RecTangularSignal
        pass

    def pulse(self, start, end):
        """Generate a finite pulse active between start and end."""

        PulseSignal=np.where(((self.t>=start)& (self.t<=end)),1,0)
        return PulseSignal
        pass


# =====================================================
# Composite Signal Class
# =====================================================
class CompositeSignal(ContinuousSignal):
    """
    Combines multiple signals into a single composite signal.
    """

    def __init__(self, t):
        super().__init__(t)
        self.components = []

    def add_component(self, signal):
        """
        Add a signal component to the composite signal.
        """
        self.components.append(signal)
        pass

    def values(self):
        """
        Sum all signal components.
        """
        Sum=np.zeros_like(self.t)
        
        for Sig in self.components:
            Sum+=Sig

        return Sum    
        pass


# =====================================================
# Continuous Fourier Transform Analyzer
# =====================================================
class CFTAnalyzer:
    """
    Computes the Continuous Fourier Transform (CFT)
    using numerical integration (np.trapz).
    """

    def __init__(self, signal, t, frequencies):
        self.signal = signal
        self.t = t
        self.frequencies = frequencies

    def compute_cft(self):
        """
        Compute real and imaginary parts of the CFT.
        """

        real_CFT=np.zeros_like(self.frequencies)
        imaginary_CFT=np.zeros_like(self.frequencies)
        x=self.signal.values()

        for i,freq in enumerate(self.frequencies):

            real_CFT[i]=np.trapezoid(x*np.cos(2*np.pi*freq*self.t),self.t)
            imaginary_CFT[i]=-(np.trapezoid(x*np.sin(2*np.pi*freq*self.t),self.t))

        return real_CFT,imaginary_CFT       

        pass

    def plot_spectrum(self):
        """
        Plot magnitude spectrum of the signal.
        """

        real_part,imaginary_part=self.compute_cft()
        magnitude=np.sqrt(real_part**2+imaginary_part**2)

        plt.plot(self.frequencies,magnitude)
        plt.xlabel("Frequnecy f")
        plt.ylabel("Magnitude X(f)")
        plt.title("CFT Spectrum")
        plt.grid(True)
        plt.show()

        pass


# =====================================================
# Inverse Continuous Fourier Transform
# =====================================================
class InverseCFT:
    """
    Reconstructs time-domain signal using ICFT.
    """

    def __init__(self, spectrum, frequencies, t):
        self.spectrum = spectrum
        self.frequencies = frequencies
        self.t = t

    def reconstruct(self):
        """
        Perform inverse CFT using numerical integration.
        """

        realPart,imaginaryPart=self.spectrum
        real_ICFT=np.zeros_like(self.t)

        for i,time in enumerate(self.t):

            realterm=(realPart*np.cos(2*np.pi*self.frequencies*time)-imaginaryPart*np.sin(2*np.pi*self.frequencies*time))
            real_ICFT[i]=np.trapezoid(realterm,self.frequencies)

        return real_ICFT
        pass


# =====================================================
# Main Execution (Task 1)
# =====================================================
t = np.linspace(-4, 4, 3000)
gen = SignalGenerator(t)

composite = CompositeSignal(t)
composite.add_component(gen.sine(2, 1))
composite.add_component(gen.cosine(0.5, 3))
composite.add_component(gen.square(1, 1))
composite.add_component(gen.cubic(1) * gen.rectangular(2))

composite.plot("Composite Signal")

frequencies = np.linspace(-10,10,1000)
cft = CFTAnalyzer(composite, t, frequencies)
cft.plot_spectrum()

icft = InverseCFT(cft.compute_cft(), frequencies, t)
x_rec = icft.reconstruct()

plt.plot(t, composite.values(), label="Original")
plt.plot(t, x_rec, '--', label="Reconstructed")
plt.legend()
plt.title("Reconstruction using ICFT")
plt.show()
