"""Where people are in a frame: DeepLabV3-ResNet101 (torchvision, COCO with VOC labels, class 15 = person).
Used by the board tracker so that a teacher who stands still is never taken for board content.

  from lens.person import PersonMask
  pm = PersonMask()            # GPU if available
  masks = pm([img_bgr, ...])   # list of bool HxW arrays, True = person
"""
import numpy as np
import torch
import torch.nn.functional as F

PERSON = 15


class PersonMask:
    def __init__(self, device=None, short=520):
        import torchvision.models.segmentation as S
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        w = S.DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
        self.m = S.deeplabv3_resnet101(weights=w).eval().to(self.dev)
        if self.dev == "cuda":
            self.m = self.m.half()
        self.short = short
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.dev).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.dev).view(1, 3, 1, 1)

    def __call__(self, imgs, thr=0.5):
        """GPU memory is shared with other models (the board reader, the resume LLM): when it runs short, the batch
        is split (same results, frames are independent); if one frame still does not fit, the model moves to the
        CPU for the rest of the run (slower, never a failed lesson)."""
        try:
            return self._masks(imgs, thr)
        except torch.OutOfMemoryError:
            pass  # retried below, outside the except block, so the failed attempt's GPU memory is freed first
        torch.cuda.empty_cache()
        if len(imgs) > 1:
            h = len(imgs) // 2
            return self(imgs[:h], thr) + self(imgs[h:], thr)
        if self.dev != "cuda":
            raise torch.OutOfMemoryError("person model: out of memory on the CPU")
        print("person model: GPU memory full, continuing on the CPU", flush=True)
        self.dev = "cpu"
        self.m = self.m.to("cpu").float()  # moved first, converted on the CPU (no new GPU memory needed)
        self.mean, self.std = self.mean.cpu(), self.std.cpu()
        torch.cuda.empty_cache()
        return self._masks(imgs, thr)

    @torch.no_grad()
    def _masks(self, imgs, thr):
        H, W = imgs[0].shape[:2]
        s = self.short / min(H, W)
        h, w = int(round(H * s / 8) * 8), int(round(W * s / 8) * 8)
        x = torch.from_numpy(np.stack([im[..., ::-1] for im in imgs]).copy()).to(self.dev)  # BGR -> RGB
        x = x.permute(0, 3, 1, 2).float() / 255
        x = F.interpolate(x, (h, w), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        if self.dev == "cuda":
            x = x.half()
        p = self.m(x)["out"].float().softmax(1)[:, PERSON:PERSON + 1]
        p = F.interpolate(p, (H, W), mode="bilinear", align_corners=False)[:, 0]
        return [m for m in (p > thr).cpu().numpy()]
