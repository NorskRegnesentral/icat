__author__      = "Anders U. Waldeland"
__copyright__   = "Copyright 2025, Norsk Regnesentral"

from collections.abc import Iterable
from datetime import datetime

import numpy as np

STATE_UNLABELLED = -1


class ImageClusterData():
    """Store image paths, coordinates and label information."""

    def __init__(self, path_to_images, x, y, classes, labels):
        """Initialize the data object and load existing labels if provided."""
        if classes is None:
            classes = []
        self.classes = classes
        self.path_to_images = path_to_images
        self.x = x
        self.y = y
        self.class_state = np.zeros(len(x), dtype='int16') + STATE_UNLABELLED
        self.n_times_img_clicked = np.zeros(len(x), dtype='uint64')
        self.img_selected = np.zeros(len(x), dtype='bool')
        self.inds_of_imgs_in_scatter = None
        now = datetime.now()

        if labels is not None:
            paths_as_dict = dict(zip(self.path_to_images, range(0, len(self.path_to_images))))
            try:
                for line in labels:
                    if line.startswith('#'):
                        continue
                    file, cls = line.split(';')

                    cls = int(cls.strip(' '))
                    try:
                        ind = paths_as_dict[file]
                    except KeyError:  # File is not in list
                        continue
                    self.class_state[ind] = cls
            except Exception as e:
                print('Failed to parse label-file')
                raise e
        self.labels = None

    def get_labels(self):
        """Return all labelled images formatted for export."""
        now = datetime.now()
        info = '# Exported from iCat on {} with {} annotations'.format(
            now.strftime("%m/%d/%Y, %H:%M:%S"),
            int(np.sum(self.class_state != STATE_UNLABELLED))
        )
        class_str = '# classes = ["' + '","'.join(self.classes) + '"]'
        return [info] + [class_str] + [
            "{}; {}".format(self.path_to_images[i], int(self.class_state[i]))
            for i in range(len(self)) if self.class_state[i] != STATE_UNLABELLED
        ]

    def set_class_of_selected(self, new_class_label):
        """Assign ``new_class_label`` to all selected images."""
        self.class_state[self.img_selected] = new_class_label

    def get_class_label(self, indexes):
        """Return class labels for the given ``indexes``."""
        return self.class_state[np.array(indexes)]

    def update_if_img_was_clicked(self, index, n_clicks):
        """Update selection state if an image was clicked more times than before."""
        if isinstance(index, Iterable):
            return [self.update_if_img_was_clicked(i, nc) for i, nc in zip(index, n_clicks)]

        if n_clicks is None:
            return False

        elif n_clicks > self.n_times_img_clicked[index]:
            self.n_times_img_clicked[index] = n_clicks
            self.toggle_selected_state(index)
            return True

        else:
            return False

    def is_img_selected(self, index):
        """Check whether the image at ``index`` is selected."""
        if isinstance(index, Iterable):
            return [self.is_img_selected(i) for i in index]
        if not len(self.classes):
            return False
        return self.img_selected[index]

    def toggle_selected_state(self, index):
        """Invert the selection state for the given image(s)."""
        if isinstance(index, Iterable):
            return [self.is_img_selected(i) for i in index]
        self.img_selected[index] = not self.img_selected[index]

    def select_img(self, index):
        """Mark the given image(s) as selected."""
        if isinstance(index, Iterable):
            return [self.select_img(i) for i in index]
        if not len(self.classes):
            return
        self.img_selected[index] = True

    def unselect_all(self):
        """Clear the selection state for all images."""
        self.img_selected[:] = False

    def __len__(self):
        """Return the total number of images."""
        return len(self.x)