// Render the source mark into the macOS Dock footprint during packaging.
// Round each native size to whole pixels to keep edges aligned.
import AppKit

let source = URL(fileURLWithPath: CommandLine.arguments[1])
let output = URL(fileURLWithPath: CommandLine.arguments[2], isDirectory: true)
guard let original = NSImage(contentsOf: source),
      let icon = original.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
    fatalError("Cannot decode the app icon")
}
for base in [16, 32, 128, 256, 512] {
    for scale in [1, 2] {
        let pixels = base * scale
        let ctx = CGContext(data: nil, width: pixels, height: pixels, bitsPerComponent: 8,
                            bytesPerRow: pixels * 4, space: CGColorSpaceCreateDeviceRGB(),
                            bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)!
        let inset = (CGFloat(pixels) * 100 / 1024).rounded(.toNearestOrEven)
        let side = CGFloat(pixels) - inset * 2
        let tile = CGRect(x: inset, y: inset, width: side, height: side)
        ctx.interpolationQuality = .high
        ctx.setShouldAntialias(true)
        ctx.addPath(CGPath(roundedRect: tile, cornerWidth: side * 0.225,
                           cornerHeight: side * 0.225, transform: nil))
        ctx.clip()
        ctx.draw(icon, in: tile)
        let bitmap = NSBitmapImageRep(cgImage: ctx.makeImage()!)
        let name = "icon_\(base)x\(base)" + (scale == 2 ? "@2x.png" : ".png")
        try bitmap.representation(using: .png, properties: [:])!.write(to: output.appendingPathComponent(name))
    }
}
