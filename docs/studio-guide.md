# Light Curve Studio guide

Astro LC opens light-curve and target-pixel FITS files, plots flux over time, and creates instrument-corrected light curves with Pixel Level Decorrelation (PLD). PLD replaces the former summed-flux layer and aperture extraction method. Use the panel handles to resize the workspace.

## Open an observation

- Choose **Search MAST**, select **Light curves**, **Target pixel files**, or **TESS cutouts**, and enter a target name, catalog ID, or coordinate string. Open **Filters** to narrow the search. Product searches offer mission, author, exposure, radius, quarter, month, campaign, sector, and result-limit filters; cutout searches offer sectors.
- Choose the download icon on a result, then **Load into studio**. For TESS cutouts, enter a width and height; the default is 5 × 5 pixels, and the maximum area is 10,000 pixels. **Save FITS** downloads the file instead.
- Choose **Open FITS** to open a local file. The browser reads FITS and gzip-compressed FITS locally.

Choose an open file in **Datasets** to switch between observations; use its × button to close it. **Download history** stores downloaded archive files in browser storage, so you can reopen, save, or remove them without another archive request. If storage is unavailable, the file can still be used in the current session. Clearing browser site data removes this history.

**Save FITS** in the main toolbar saves the original file, not derived curves or apertures. Open datasets, aperture definitions, layer visibility, and pixel selections are session state and do not survive a page reload. Closing a dataset discards its session state; removing a download-history entry deletes its cached file and metadata.

## Inspect flux and time

The **Light Curve** tab plots the available flux layers. Click a layer button above the chart to show or hide it. A layer can be an original FITS flux column, the default **PLD Flux**, a selected pixel, a PLD-corrected aperture, or a **PLD Preview**. The button color matches its curve. Use a layer's **…** menu for its available actions.

- Hover the light curve to inspect the nearest cadence; click or drag horizontally to select or scrub time. The image follows the selected cadence. The × in either time readout clears the selection and returns the image to its median frame.
- Press and drag the Command key (⌘) across the plot to zoom into a time range. **Zoom in** zooms around the center; **Reset zoom** or a double-click restores the full range. Zoom changes the view, not the data.
- With the plot focused, use arrow keys to move between cadences, Home/End to jump to the first/last cadence in view, and Escape to clear the selected time.
- **Hide flagged cadences**, when available, shows only cadences whose quality flag equals zero. **Normalize flux** divides each visible curve by its own median after the quality filter; curves without a positive median are omitted and identified in a message. Both are display choices and leave the source file unchanged.
- In a source, pixel, or custom layer's **…** menu, enable **Remove Outliers** to apply iterative 5σ flux clipping to that layer. It runs after the quality filter and before display normalization, with up to five iterations. Disable it to restore the unclipped curve. This layer operation is independent of pipeline quality flags and can also reject real astronomical extremes, so inspect the result. The selected source's Flux Distribution uses the same outlier setting. The setting lasts while the dataset is open; it does not modify the source arrays or saved FITS file. See [layer operations](layer-operations.md) for state ownership and Lightkurve correspondence.
- **Flux distribution** shows a histogram of the selected source series: an original FITS flux column for light-curve files, or corrected **PLD Flux** for pixel files. It has a source selector when needed and excludes custom aperture and individual pixel layers. The quality filter applies there as well.

When both `PDCSAP_FLUX` and `SAP_FLUX` are available, the studio initially displays and normalizes both; otherwise it initially displays the first available flux series without normalization. Pre-extracted FITS flux columns retain their original values. A target pixel file initially displays **PLD Flux**, calculated in a browser worker using the source aperture and correction defaults from the [reference implementation](https://github.com/lightkurve/lightkurve/blob/f762d52b09f0e928b691e4a5700dcb849fcbcb27/src/lightkurve/correctors/pldcorrector.py). The default source aperture uses a robust 3σ threshold and the connected region nearest the image center. This differs from the editable **Auto-select** threshold described below.

PLD estimates instrumental variation using pixel measurements and returns one corrected flux value per retained cadence. It does not alter the pixel images. It requires usable pixel uncertainties from FITS `FLUX_ERR`; unavailable uncertainties, invalid fit inputs, or unsupported fit size produce a visible **PLD unavailable** message rather than an uncorrected sum. Pixel inspection and **Inspect FITS** remain available. A retained PCA component whose variation is numerically indistinguishable from zero produces a sensitivity warning: higher-order correction can depend on the numerical basis selected by the solver. PLD can also affect real astronomical signals, so inspect a corrected curve before interpreting it. Implementation and numerical compatibility details are in the [technical overview](architecture.md#pld-extraction-and-numerical-compatibility).

## Inspect pixels

The Pixels window shows a median frame when no time is selected. Each pixel in that frame is the median of its finite values over the loaded file's frames. Select a time on the light curve or use play/pause to view individual frames. Playback speeds are 2, 4, 8, and 16 frames per second and loop through the available cadences.

On the original image, click a pixel to plot its individual flux curve; click it again to clear a single-pixel selection. Drag a box to replace the selection, Command-click (⌘-click) to toggle a pixel, or Command-drag to add a box. When the image is focused, arrow keys move the pixel cursor and Enter/Space selects it; Command modifies the selection. **Clear selected pixels** above the light curve clears all selected pixels.

The label beside **Pixels** identifies the image's active layer:

- With one visible aperture layer, the image shows that aperture: pixels outside its mask display zero flux. You can hover or use arrow keys to inspect pixel values, but selection is disabled.
- With multiple visible layers, the original pixel image is shown and labeled **PLD Flux**, even if that curve is hidden. With no visible layers, the original image remains visible. This label identifies the associated light-curve source; the image still shows the original pixel measurements.
- Otherwise, the label identifies the one visible source or pixel layer. Its color dot matches the corresponding light-curve layer.

Apertures are not inferred from the individual pixel curves currently selected. To make one, use **Auto-select**.

## Create and manage apertures

1. Choose **Auto-select** in the Pixels window. Playback stops and the median frame appears.
2. Move the **Threshold** slider or enter a nonnegative sigma value. The default is 10σ. The cutoff is the median of the finite pixel values in the median image plus the threshold times their population standard deviation. Pixels strictly above the cutoff are selected. A bright source can affect this image-wide standard deviation, so adjust the threshold if it selects no pixels.
3. Review the outlines on the image, the sorted median-pixel-brightness bars, and the **PLD Preview** curve. Hover a pixel or bar to highlight its counterpart. Click pixels or bars to edit the proposed mask; **Reset to Threshold** discards manual edits. Changing the threshold also resets manual edits. The preview displays a calculation status while its correction runs and an explanation when PLD is unavailable for the proposed aperture.
4. Choose **Use as Aperture** to create a new PLD-corrected layer. **Cancel** discards the preview and restores the time selected before auto-select; playback remains paused.

Each saved aperture uses its selected pixels as the PLD source aperture. The correction fits pixel/background regressors and a smooth stellar component using the reference defaults for the file's mission. The long-term stellar component is restored by default. The curve is labeled with the aperture name followed by **PLD**. Preview and saved-aperture extraction use the same method, and completed fits are cached while the chart is open. Invalid cadences retain their position in the observation timeline but have no plotted corrected flux value. An aperture that cannot be corrected shows its failure message without falling back to a sum.

Create more apertures by repeating the process. In an aperture layer's **…** menu, rename or remove it, or choose **Show only this aperture** to hide the other layers and display its masked image. Toggle other layer buttons to compare curves again.

## Inspect the FITS file

Choose **Inspect FITS** for the active file, then select an HDU:

- **Header** displays its stored 80-character header cards.
- **Data** pages through table cells, image/cube pixels, and random-group values, as applicable.
- **Bytes** shows hexadecimal bytes with zero-based offsets in the decompressed FITS stream.

Tile-compressed extensions are shown as stored compressed tiles. If a file has no usable light curve, the studio reports that in the chart; the FITS inspector can still show its contents.
