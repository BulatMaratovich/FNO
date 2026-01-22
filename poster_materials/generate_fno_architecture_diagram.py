"""Generate FNO Architecture Diagram for Scientific Poster."""

import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

def create_fno_architecture_diagram():
    """Create a detailed FNO architecture diagram."""

    fig, ax = plt.subplots(1, 1, figsize=(16, 10))
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 10)
    ax.axis('off')

    # Colors
    color_input = '#E8F4F8'
    color_lift = '#B3E5FC'
    color_spectral = '#4FC3F7'
    color_pointwise = '#81C784'
    color_activation = '#FFB74D'
    color_projection = '#B3E5FC'
    color_output = '#E8F4F8'
    color_fft = '#9575CD'

    # Title
    ax.text(8, 9.5, 'Fourier Neural Operator (FNO) Architecture',
            ha='center', va='top', fontsize=20, fontweight='bold')

    # Input
    input_box = FancyBboxPatch((0.5, 7.5), 1.5, 1.2,
                               boxstyle="round,pad=0.1",
                               edgecolor='black', facecolor=color_input, linewidth=2)
    ax.add_patch(input_box)
    ax.text(1.25, 8.1, 'Input\n(x)', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(1.25, 7.7, '4 channels:\n• Pressure\n• Saturation\n• Permeability\n• Wells',
            ha='center', va='top', fontsize=8)

    # Arrow: Input -> Lifting
    arrow1 = FancyArrowPatch((2.0, 8.1), (2.8, 8.1),
                            arrowstyle='->', mutation_scale=20, linewidth=2, color='black')
    ax.add_patch(arrow1)
    ax.text(2.4, 8.3, 'Concat\nwith grid', ha='center', va='bottom', fontsize=8)

    # Lifting Layer
    lift_box = FancyBboxPatch((2.8, 7.5), 1.5, 1.2,
                              boxstyle="round,pad=0.1",
                              edgecolor='black', facecolor=color_lift, linewidth=2)
    ax.add_patch(lift_box)
    ax.text(3.55, 8.3, 'Lifting Layer', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(3.55, 7.95, 'Conv2d\n(1×1)', ha='center', va='center', fontsize=9)
    ax.text(3.55, 7.6, f'4+3 → 64', ha='center', va='bottom', fontsize=8, style='italic')

    # Arrow: Lifting -> FNO Blocks
    arrow2 = FancyArrowPatch((4.3, 8.1), (5.0, 8.1),
                            arrowstyle='->', mutation_scale=20, linewidth=2, color='black')
    ax.add_patch(arrow2)

    # FNO Blocks (4 layers)
    fno_block_x = 5.0
    fno_block_y = 5.5
    fno_block_width = 5.5
    fno_block_height = 3.2

    # Main FNO block container
    fno_container = FancyBboxPatch((fno_block_x, fno_block_y), fno_block_width, fno_block_height,
                                   boxstyle="round,pad=0.15",
                                   edgecolor='red', facecolor='white',
                                   linewidth=3, linestyle='--')
    ax.add_patch(fno_container)
    ax.text(fno_block_x + fno_block_width/2, fno_block_y + fno_block_height + 0.2,
            'FNO Blocks (×4 layers)', ha='center', va='bottom',
            fontsize=12, fontweight='bold', color='red')

    # Inside FNO Block - Spectral Conv branch
    spectral_x = fno_block_x + 0.3
    spectral_y = fno_block_y + 1.8

    # FFT
    fft_box = FancyBboxPatch((spectral_x, spectral_y), 1.3, 0.7,
                            boxstyle="round,pad=0.05",
                            edgecolor='black', facecolor=color_fft, linewidth=1.5)
    ax.add_patch(fft_box)
    ax.text(spectral_x + 0.65, spectral_y + 0.35, 'FFT',
            ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(spectral_x + 0.65, spectral_y + 0.1, '(rfft2d)',
            ha='center', va='center', fontsize=7, style='italic')

    # Complex Mult
    cmult_x = spectral_x + 1.6
    cmult_box = FancyBboxPatch((cmult_x, spectral_y), 1.5, 0.7,
                              boxstyle="round,pad=0.05",
                              edgecolor='black', facecolor=color_spectral, linewidth=1.5)
    ax.add_patch(cmult_box)
    ax.text(cmult_x + 0.75, spectral_y + 0.45, 'Complex Mult',
            ha='center', va='center', fontsize=9, fontweight='bold')
    ax.text(cmult_x + 0.75, spectral_y + 0.2, 'Learnable\nweights',
            ha='center', va='center', fontsize=7)
    ax.text(cmult_x + 0.75, spectral_y - 0.15, 'Keep modes: 16×16',
            ha='center', va='top', fontsize=6, style='italic')

    # IFFT
    ifft_x = cmult_x + 1.8
    ifft_box = FancyBboxPatch((ifft_x, spectral_y), 1.3, 0.7,
                             boxstyle="round,pad=0.05",
                             edgecolor='black', facecolor=color_fft, linewidth=1.5)
    ax.add_patch(ifft_box)
    ax.text(ifft_x + 0.65, spectral_y + 0.35, 'IFFT',
            ha='center', va='center', fontsize=10, fontweight='bold')
    ax.text(ifft_x + 0.65, spectral_y + 0.1, '(irfft2d)',
            ha='center', va='center', fontsize=7, style='italic')

    # Arrows between FFT components
    ax.arrow(spectral_x + 1.3, spectral_y + 0.35, 0.25, 0,
            head_width=0.1, head_length=0.1, fc='black', ec='black')
    ax.arrow(cmult_x + 1.5, spectral_y + 0.35, 0.25, 0,
            head_width=0.1, head_length=0.1, fc='black', ec='black')

    # Pointwise Conv branch (parallel)
    pointwise_y = fno_block_y + 0.6
    pointwise_box = FancyBboxPatch((spectral_x, pointwise_y), 4.6, 0.7,
                                  boxstyle="round,pad=0.05",
                                  edgecolor='black', facecolor=color_pointwise, linewidth=1.5)
    ax.add_patch(pointwise_box)
    ax.text(spectral_x + 2.3, pointwise_y + 0.35, 'Pointwise Conv (1×1)',
            ha='center', va='center', fontsize=10, fontweight='bold')

    # Input to both branches
    branch_input_x = spectral_x - 0.5
    branch_input_y = (spectral_y + pointwise_y) / 2 + 0.35
    ax.plot([branch_input_x, branch_input_x], [pointwise_y + 0.35, spectral_y + 0.35],
            'k-', linewidth=2)
    ax.arrow(branch_input_x, spectral_y + 0.35, 0.4, 0,
            head_width=0.1, head_length=0.1, fc='black', ec='black')
    ax.arrow(branch_input_x, pointwise_y + 0.35, 0.4, 0,
            head_width=0.1, head_length=0.1, fc='black', ec='black')

    # Addition (sum of branches)
    add_x = ifft_x + 1.5
    add_y = (spectral_y + pointwise_y) / 2 + 0.35
    ax.add_patch(plt.Circle((add_x, add_y), 0.25, color='white', ec='black', linewidth=2))
    ax.text(add_x, add_y, '+', ha='center', va='center', fontsize=16, fontweight='bold')

    # Arrows to addition
    ax.plot([ifft_x + 1.3, add_x - 0.25], [spectral_y + 0.35, add_y],
            'k-', linewidth=1.5)
    ax.plot([spectral_x + 4.6, add_x - 0.25], [pointwise_y + 0.35, add_y],
            'k-', linewidth=1.5)

    # GELU Activation
    gelu_x = add_x + 0.5
    gelu_y = add_y - 0.35
    gelu_box = FancyBboxPatch((gelu_x, gelu_y), 0.8, 0.7,
                             boxstyle="round,pad=0.05",
                             edgecolor='black', facecolor=color_activation, linewidth=1.5)
    ax.add_patch(gelu_box)
    ax.text(gelu_x + 0.4, gelu_y + 0.35, 'GELU',
            ha='center', va='center', fontsize=9, fontweight='bold')

    # Arrow: addition to GELU
    ax.arrow(add_x + 0.25, add_y, 0.2, 0,
            head_width=0.1, head_length=0.1, fc='black', ec='black')

    # Loop back arrow (4 iterations)
    loop_start_x = gelu_x + 0.8
    loop_start_y = gelu_y + 0.35
    loop_end_y = spectral_y + 0.8
    ax.annotate('', xy=(branch_input_x, branch_input_y + 0.5),
                xytext=(loop_start_x + 0.3, loop_start_y),
                arrowprops=dict(arrowstyle='->', lw=2, color='red', linestyle='--'))
    ax.text(loop_start_x + 0.5, loop_start_y + 0.8, '×4',
            ha='center', va='center', fontsize=11, fontweight='bold', color='red',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='red'))

    # Arrow: FNO blocks -> Projection
    arrow3 = FancyArrowPatch((10.5, 8.1), (11.3, 8.1),
                            arrowstyle='->', mutation_scale=20, linewidth=2, color='black')
    ax.add_patch(arrow3)

    # Projection Layer
    proj_box = FancyBboxPatch((11.3, 7.5), 1.5, 1.2,
                              boxstyle="round,pad=0.1",
                              edgecolor='black', facecolor=color_projection, linewidth=2)
    ax.add_patch(proj_box)
    ax.text(12.05, 8.3, 'Projection', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(12.05, 7.95, 'Conv2d\n(1×1)', ha='center', va='center', fontsize=9)
    ax.text(12.05, 7.6, f'64 → 2', ha='center', va='bottom', fontsize=8, style='italic')

    # Arrow: Projection -> Output
    arrow4 = FancyArrowPatch((12.8, 8.1), (13.5, 8.1),
                            arrowstyle='->', mutation_scale=20, linewidth=2, color='black')
    ax.add_patch(arrow4)

    # Output
    output_box = FancyBboxPatch((13.5, 7.5), 1.5, 1.2,
                                boxstyle="round,pad=0.1",
                                edgecolor='black', facecolor=color_output, linewidth=2)
    ax.add_patch(output_box)
    ax.text(14.25, 8.1, 'Output\n(ŷ)', ha='center', va='center', fontsize=11, fontweight='bold')
    ax.text(14.25, 7.7, '2 channels:\n• Pressure\n• Saturation',
            ha='center', va='top', fontsize=8)

    # Add legend for Spectral Convolution
    legend_y = 4.5
    ax.text(0.5, legend_y, 'Key Components:', fontsize=12, fontweight='bold')

    # Spectral Conv explanation
    ax.text(0.5, legend_y - 0.5, '• Spectral Convolution:', fontsize=10, fontweight='bold')
    ax.text(0.7, legend_y - 0.8, '  - Transforms to frequency domain (FFT)', fontsize=8)
    ax.text(0.7, legend_y - 1.1, '  - Multiplies with learnable complex weights', fontsize=8)
    ax.text(0.7, legend_y - 1.4, '  - Transforms back to spatial domain (IFFT)', fontsize=8)
    ax.text(0.7, legend_y - 1.7, '  - Only keeps low-frequency modes (16×16)', fontsize=8)

    # Pointwise Conv explanation
    ax.text(0.5, legend_y - 2.2, '• Pointwise Conv (1×1):', fontsize=10, fontweight='bold')
    ax.text(0.7, legend_y - 2.5, '  - Local spatial operations', fontsize=8)
    ax.text(0.7, legend_y - 2.8, '  - Skip connection pathway', fontsize=8)

    # Model size info
    ax.text(0.5, legend_y - 3.4, 'Model Configuration:', fontsize=10, fontweight='bold')
    ax.text(0.7, legend_y - 3.7, f'  Hidden channels: 64', fontsize=8)
    ax.text(0.7, legend_y - 4.0, f'  FNO layers: 4', fontsize=8)
    ax.text(0.7, legend_y - 4.3, f'  Fourier modes: 16 × 16', fontsize=8)

    plt.tight_layout()
    return fig

if __name__ == '__main__':
    fig = create_fno_architecture_diagram()
    plt.savefig('/home/user/FNO/poster_materials/fno_architecture_diagram.png',
                dpi=300, bbox_inches='tight', facecolor='white')
    plt.savefig('/home/user/FNO/poster_materials/fno_architecture_diagram.pdf',
                bbox_inches='tight', facecolor='white')
    print("✓ Diagram saved to:")
    print("  - fno_architecture_diagram.png (300 DPI)")
    print("  - fno_architecture_diagram.pdf (vector)")
