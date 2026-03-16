
export interface Point {
  x: number;
  y: number;
}

export interface BoundingBox {
  id: number;
  label: string;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface ImageAnnotation {
  id: string;
  url: string;
  boxes: BoundingBox[];
  naturalWidth?: number;
  naturalHeight?: number;
  /** True if the image had a saved labeler annotation when it was loaded from the server */
  hadLabelerAnnotation?: boolean;
}

// Represents the raw bounding box data from the API: [classId, x1, y1, x2, y2]
export type ApiBoundingBoxTuple = [string, number, number, number, number];

// Represents the raw payload for a single image from the API
export interface ApiImagePayload {
  image_id: string;
  image_url: string;
  image_width: number;
  image_height: number;
  classes: { [key: string]: string };
  default_bbox: ApiBoundingBoxTuple[];
  labeler_bbox: ApiBoundingBoxTuple[];
  labeler_annotated: boolean;
}
