"""Align a brain with the average Radiata brain."""

import nibabel as nib
import numpy as np
import SimpleITK as sitk

SMOOTHING_MM = 0.5
MAX_STEP_MM = 3.0
SEED = 1


def to_sitk(volume: np.ndarray, affine: np.ndarray) -> sitk.Image:
    """Convert a volume and its nibabel affine to an ITK image."""
    image = sitk.GetImageFromArray(volume.astype(np.float32).transpose(2, 1, 0))
    # ITK points the first two axes the other way around.
    affine = np.diag([-1.0, -1.0, 1.0, 1.0]) @ affine
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    image.SetSpacing(spacing.tolist())
    image.SetOrigin(affine[:3, 3].tolist())
    image.SetDirection((affine[:3, :3] / spacing).ravel().tolist())
    return image


def _optimize(
    fixed: sitk.Image, moving: sitk.Image, transform: sitk.Transform, shrink: list[int]
) -> None:
    """Improve the transform step by step, from a coarse to a fine view of the brain."""
    method = sitk.ImageRegistrationMethod()
    method.SetMetricAsCorrelation()
    method.SetMetricSamplingStrategy(method.REGULAR)
    # Without a fixed seed the same scan would come out slightly different every time.
    method.SetMetricSamplingPercentage(0.25, seed=SEED)
    method.SetInterpolator(sitk.sitkLinear)
    # Steps are limited in millimetres. Otherwise the first step can turn a brain upside down.
    method.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0,
        minStep=1e-4,
        numberOfIterations=150,
        relaxationFactor=0.6,
        estimateLearningRate=method.Once,
        maximumStepSizeInPhysicalUnits=MAX_STEP_MM,
    )
    method.SetOptimizerScalesFromPhysicalShift()
    method.SetShrinkFactorsPerLevel(shrink)
    method.SetSmoothingSigmasPerLevel([factor * 0.75 for factor in shrink])
    method.SetInitialTransform(transform, inPlace=True)
    method.Execute(fixed, moving)


def align(brain: np.ndarray, affine: np.ndarray, template: nib.Nifti1Image) -> np.ndarray:
    """Move, turn, scale and shear the brain so that it lies on the template."""
    fixed = to_sitk(np.asarray(template.dataobj), template.affine)
    moving = to_sitk(brain, affine)
    start = sitk.CenteredTransformInitializer(
        fixed,
        moving,
        sitk.Similarity3DTransform(),
        sitk.CenteredTransformInitializerFilter.MOMENTS,
    )
    similar = sitk.Similarity3DTransform(start)
    _optimize(fixed, moving, similar, [4, 2])
    full = sitk.AffineTransform(3)
    full.SetMatrix(similar.GetMatrix())
    full.SetTranslation(similar.GetTranslation())
    full.SetCenter(similar.GetCenter())
    _optimize(fixed, moving, full, [2, 1])
    # The target voxels are larger, so a light blur keeps scanner noise from standing out.
    moving = sitk.SmoothingRecursiveGaussian(moving, SMOOTHING_MM)
    moved = sitk.Resample(moving, fixed, full, sitk.sitkLinear, 0.0)
    return sitk.GetArrayFromImage(moved).transpose(2, 1, 0)


def similarity(volume: np.ndarray, template: np.ndarray) -> float:
    """Correlate a volume with the template inside the brain. Bad alignments score low."""
    inside = template > 0.1
    return float(np.corrcoef(volume[inside], template[inside])[0, 1])
