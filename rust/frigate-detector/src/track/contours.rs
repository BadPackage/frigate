//! The outer contours of a binary image, as `cv2.findContours` with
//! `RETR_EXTERNAL` finds them: one per 8-connected blob that doesn't sit in a
//! hole of another, with the area `cv2.contourArea` gives its border polygon.

use super::image::Image;

/// An outer contour: its polygon's area and its bounding rectangle
/// (x, y, width, height), as `cv2.boundingRect` gives it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Contour {
    pub area: f64,
    pub x: usize,
    pub y: usize,
    pub width: usize,
    pub height: usize,
}

/// Neighbor offsets, counterclockwise on screen starting east.
const DIRS: [(i64, i64); 8] = [
    (1, 0),
    (1, -1),
    (0, -1),
    (-1, -1),
    (-1, 0),
    (-1, 1),
    (0, 1),
    (1, 1),
];

/// The outer contours of the nonzero pixels, in the order OpenCV returns
/// them: last found (in raster order of their first pixel) first.
pub fn external_contours(image: &Image) -> Vec<Contour> {
    // padded with a frame of background, as OpenCV does
    let w = image.width + 2;
    let h = image.height + 2;
    let mut fg = vec![false; w * h];

    for y in 0..image.height {
        for x in 0..image.width {
            fg[(y + 1) * w + x + 1] = image.at(x, y) != 0;
        }
    }

    // the background around everything: 4-connected to the padding
    let mut outside = vec![false; w * h];
    let mut stack = vec![0usize];
    outside[0] = true;

    while let Some(i) = stack.pop() {
        let (x, y) = (i % w, i / w);
        let mut visit = |j: usize| {
            if !fg[j] && !outside[j] {
                outside[j] = true;
                stack.push(j);
            }
        };

        if x > 0 {
            visit(i - 1);
        }
        if x + 1 < w {
            visit(i + 1);
        }
        if y > 0 {
            visit(i - w);
        }
        if y + 1 < h {
            visit(i + w);
        }
    }

    let mut seen = vec![false; w * h];
    let mut found = Vec::new();

    for start in 0..w * h {
        if !fg[start] || seen[start] {
            continue;
        }

        // the blob, 8-connected, for its bounding box
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
        stack.push(start);
        seen[start] = true;

        while let Some(i) = stack.pop() {
            let (x, y) = (i % w, i / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);

            for (dx, dy) in DIRS {
                let j = ((y as i64 + dy) * w as i64 + x as i64 + dx) as usize;

                if fg[j] && !seen[j] {
                    seen[j] = true;
                    stack.push(j);
                }
            }
        }

        // the first pixel in raster order has background to its left, which
        // is the background around the blob: only blobs in the outer
        // background are external
        if !outside[start - 1] {
            continue;
        }

        found.push(Contour {
            area: trace_area(&fg, w, start),
            x: x0 - 1,
            y: y0 - 1,
            width: x1 - x0 + 1,
            height: y1 - y0 + 1,
        });
    }

    found.reverse();
    found
}

/// The area of the outer border of the blob whose first raster pixel is
/// `start`, followed as Suzuki and Abe do.
fn trace_area(fg: &[bool], w: usize, start: usize) -> f64 {
    let pos = |i: usize| (i % w, i / w);
    let step = |i: usize, d: usize| -> usize {
        let (x, y) = pos(i);
        ((y as i64 + DIRS[d].1) * w as i64 + x as i64 + DIRS[d].0) as usize
    };

    // look clockwise around the start from its west neighbor
    let mut first = None;

    for k in 1..=8 {
        let d = (4 + 8 - k) % 8;

        if fg[step(start, d)] {
            first = Some(d);
            break;
        }
    }

    let Some(first_dir) = first else {
        return 0.0;
    };

    let first_pixel = step(start, first_dir);
    let mut points = vec![pos(start)];
    let mut current = start;
    // direction from current back to the previous border pixel
    let mut back = first_dir;

    loop {
        // counterclockwise from the one after the previous pixel
        let mut next = None;

        for k in 1..=8 {
            let d = (back + k) % 8;

            if fg[step(current, d)] {
                next = Some(d);
                break;
            }
        }

        let d = next.expect("the blob has more than one pixel");
        let pixel = step(current, d);

        if pixel == start && current == first_pixel {
            break;
        }

        back = (d + 4) % 8;
        current = pixel;
        points.push(pos(current));
    }

    let mut twice = 0i64;

    for (i, &(x0, y0)) in points.iter().enumerate() {
        let (x1, y1) = points[(i + 1) % points.len()];
        twice += x0 as i64 * y1 as i64 - x1 as i64 * y0 as i64;
    }

    (twice as f64 * 0.5).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_square_has_the_area_of_its_pixel_centers() {
        let mut image = Image::new(6, 6, 1);

        for y in 1..4 {
            for x in 1..5 {
                image.data[y * 6 + x] = 255;
            }
        }

        let found = external_contours(&image);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].area, 6.0);
        assert_eq!(
            (found[0].x, found[0].y, found[0].width, found[0].height),
            (1, 1, 4, 3)
        );
    }
}
