from pathlib import Path
from typing import Optional, Union

import matplotlib.pyplot as plt
from matplotlib.figure import Figure


def _finish_figure(
    figure: Figure,
    savefig: Optional[Union[str, Path]],
    show: bool
) -> Optional[Figure]:
    if savefig is not None:
        path = Path(savefig)
        path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(path, dpi=300, format='png', bbox_inches='tight')

    if show:
        plt.show()
        plt.close(figure)
        return None

    return figure
