import Foundation
import Testing
@testable import SwiftMP3

@Suite struct RegionSplitTests {
  @Test func defaultSplitFitsSideInformation() {
    #expect(MPEG.subdivision.count == 23)
    for (bands, split) in MPEG.subdivision.enumerated() {
      let (r0, r1) = split
      #expect((0...15).contains(r0) && (0...7).contains(r1))
      if bands >= 3 {
        // Both regions hold at least one band and end before the last big-values band.
        #expect(r0 + r1 + 2 <= bands - 1)
      }
    }
  }

  #if DEBUG
  /// Measures the region fractions behind ``MPEG/regionFractions``. Opt in with a folder
  /// of WAV files; see PROVENANCE.md for how the shipped values were measured:
  ///
  ///     swift build --build-tests -c release -Xswiftc -enable-testing -Xswiftc -DDEBUG
  ///     REGION_CORPUS=/path/to/wavs swift test --skip-build -c release \
  ///       -Xswiftc -enable-testing -Xswiftc -DDEBUG --filter RegionSplitTests
  @Test(.enabled(if: ProcessInfo.processInfo.environment["REGION_CORPUS"] != nil))
  func measureRegionFractions() throws {
    let folder = URL(fileURLWithPath: ProcessInfo.processInfo.environment["REGION_CORPUS"]!)
    let files = try FileManager.default.contentsOfDirectory(at: folder, includingPropertiesForKeys: nil)
      .filter { $0.pathExtension.lowercased() == "wav" }
      .sorted { $0.path < $1.path }
    try #require(!files.isEmpty)

    let costs = RegionCostAccumulator()
    Quantizer.observer = { costs.add($0, $1) }
    defer { Quantizer.observer = nil }

    let settings: [(rate: Int, kbps: Int, vbr: Bool, mono: Bool)] = [
      (44_100, 128, false, false), (44_100, 64, false, false), (44_100, 192, false, false),
      (44_100, 320, true, false), (48_000, 128, false, false), (32_000, 96, false, false),
      (22_050, 48, false, false), (16_000, 32, false, true), (11_025, 24, false, true),
      (8_000, 16, false, true),
    ]
    for file in files {
      var reader = try WAVReader(url: file)
      var channels = [[Float]](repeating: [], count: reader.channelCount)
      while true {
        let block = try reader.read(frames: 1 << 16)
        if block[0].isEmpty { break }
        for c in channels.indices { channels[c] += block[c] }
      }
      let stereo = channels.count >= 2 ? Array(channels[0..<2]) : [channels[0], channels[0]]
      let mono = [zip(stereo[0], stereo[1]).map { ($0 + $1) / 2 }]
      for s in settings {
        costs.rate = s.rate
        let options = MP3EncoderOptions(
          sampleRate: reader.sampleRate, outputSampleRate: s.rate, bitrateKbps: s.kbps, vbr: s.vbr,
          mode: s.mono ? .mono : .jointStereo)
        _ = try MP3Encoder(options: options).encode(planar: s.mono ? mono : stereo)
      }
    }

    // Every split's total Huffman bits over the corpus, for one pair of fractions.
    func total(_ region0: Double, _ region1: Double) -> Int {
      costs.bits.reduce(0) { sum, entry in
        let (r0, r1) = MPEG.defaultRegions(bands: entry.key.bands, fractions: (region0, region1))
        return sum + entry.value[r0 * 8 + r1]
      }
    }
    let grid = (5..<100).map { Double($0) / 100 }
    var best = (bits: Int.max, region0: 0.0, region1: 0.0)
    for a in grid {
      for b in grid where b > a {
        let bits = total(a, b)
        if bits < best.bits { best = (bits, a, b) }
      }
    }
    let shipped = total(MPEG.regionFractions.region0, MPEG.regionFractions.region1)
    print("""
      Granules: \(costs.granules)
      Huffman bits with the best split for every granule: \(costs.optimum)
      Best fractions: \(best.region0), \(best.region1): \(best.bits) bits
      Shipped fractions \(MPEG.regionFractions): \(shipped) bits
      Table: \((0...22).map { MPEG.defaultRegions(bands: $0, fractions: (best.region0, best.region1)) })
      """)
  }
  #endif
}

#if DEBUG
/// Big-values Huffman bits for every `(region0_count, region1_count)` the side information
/// allows, summed over granules with the same sample rate and band count.
private final class RegionCostAccumulator: @unchecked Sendable {
  struct Key: Hashable {
    var rate: Int
    var bands: Int
  }

  private let lock = NSLock()
  var rate = 0
  private(set) var bits: [Key: [Int]] = [:]
  private(set) var granules = 0
  private(set) var optimum = 0

  func add(_ info: GranuleInfo, _ regions: RegionLayout) {
    let end = info.bigValues * 2
    guard end > 0 else { return }
    let bands = regions.longBands
    var count = 0
    while bands[count] < end { count += 1 }
    let costs = info.quantized.withUnsafeBufferPointer {
      RegionCosts($0.baseAddress!, end: end, bands: bands, tables: HuffmanTables.flat)
    }
    // Splits past band 22 can't occur; they stay 0 and the rule never picks them.
    var row = [Int](repeating: 0, count: 128)
    var best = Int.max
    for r0 in 0..<16 {
      for r1 in 0..<8 where r0 + r1 + 2 <= 22 {
        // The same clamping as `countBits`: regions end at or before the big-values end.
        var a = r0
        while a > 0 && bands[a + 1] > end { a -= 1 }
        var b = r1
        while b > 0 && bands[a + b + 2] > end { b -= 1 }
        row[r0 * 8 + r1] = costs.chooseTable(from: 0, to: a + 1).bits
          + costs.chooseTable(from: a + 1, to: a + b + 2).bits
          + costs.chooseTable(from: a + b + 2, to: 22).bits
        best = min(best, row[r0 * 8 + r1])
      }
    }
    lock.lock()
    defer { lock.unlock() }
    let key = Key(rate: rate, bands: count)
    var sums = bits[key] ?? [Int](repeating: 0, count: 128)
    for i in 0..<128 { sums[i] += row[i] }
    bits[key] = sums
    granules += 1
    optimum += best
  }
}
#endif
