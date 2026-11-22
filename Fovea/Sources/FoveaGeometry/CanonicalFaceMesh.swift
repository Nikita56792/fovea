import Foundation
import simd
import FoveaCore

/// Каноническая 3D-модель лица в системе координат головы (HCS, мм) и именованные
/// индексы лендмарков MediaPipe FaceLandmarker v2 (468 вершин лица + 10 точек радужки).
///
/// ### Конвенция «право / лево» (анатомическая, со стороны субъекта!)
/// В незеркалённом кадре камеры (OpenCV CCS: `+X` вправо на изображении, `+Y` вниз,
/// `+Z` от камеры к пользователю):
/// - **Правый глаз субъекта (`right`)** имеет `x < 0` в HCS (левая половина кадра):
///   углы `33` (внешний) и `133` (внутренний), радужка `468` (центр) и `[469, 470, 471, 472]` (лимб).
/// - **Левый глаз субъекта (`left`)** имеет `x > 0` в HCS (правая половина кадра):
///   углы `362` (внутренний) и `263` (внешний), радужка `473` (центр) и `[474, 475, 476, 477]` (лимб).
///
/// Осторожно: в исходниках MediaPipe константа `LEFT_IRIS` относится к точкам `468…472`
/// (вид со стороны зрителя на зеркальном селфи). В Fovea везде используется анатомическая
/// терминология субъекта — так же, как в `CanonicalFaceData` и `GazeSample`.
public enum CanonicalFaceMesh {

    /// Количество вершин канонического меша лица (без точек радужки).
    public static let faceVertexCount: Int = CanonicalFaceData.vertexCount
    /// Полное число выходов MediaPipe FaceLandmarker v2 (468 лица + 10 радужки).
    public static let totalLandmarkCount: Int = 478

    /// Все 468 вершин канонического лица в HCS, мм.
    public static var verticesHCS: [SIMD3<Double>] { CanonicalFaceData.verticesHCS }

    /// 33 стандартных Procrustes-лендмарка MediaPipe с исходными весами (включая челюсть/щёки).
    /// Для строгого PnP без мимического дрейфа используйте `rigidPnPWeights`.
    public static var procrustesLandmarkWeights: [(index: Int, weight: Double)] {
        CanonicalFaceData.procrustesLandmarkWeights
    }

    // MARK: - Антропометрические константы глаза

    /// Средний горизонтальный диаметр радужки человека (мм); σ ≈ 0.5 мм (docs/GEOMETRY.md §4).
    public static let irisDiameterMM = Millimeters(11.7)
    /// Средний радиус глазного яблока взрослого человека (мм).
    public static let eyeballRadiusMM = Millimeters(12.0)
    /// Смещение центра вращения глазного яблока вглубь головы (`+Z` в HCS)
    /// относительно середины отрезка между углами глаза, мм.
    public static let eyeballPosteriorOffsetMM = Millimeters(12.5)

    // MARK: - Строго жёсткие индексы для PnP (ноль губ, челюсти и бровей)

    /// Углы глаз: правый внешний (`33`), правый внутренний (`133`),
    /// левый внутренний (`362`), левый внешний (`263`).
    public static let eyeCornerIndices: [Int] = [33, 133, 362, 263]

    /// Переносица, кончик, спинка и крылья носа.
    public static let noseRigidIndices: [Int] = [4, 6, 168, 129, 358, 198, 420]

    /// Нижний край орбит (инфраорбитальный гребень, костная опора).
    public static let orbitalRimIndices: [Int] = [117, 119, 121, 346, 348, 350]

    /// Верхний лоб и латеральные височные опоры (строго выше бровей; дают 3D-размах по Y и Z).
    public static let craniumAnchorIndices: [Int] = [10, 67, 297, 143, 372, 127, 356]

    /// Ядро строго жёстких точек (17 точек: углы глаз + нос + край орбит).
    public static let coreRigidPnPIndices: [Int] =
        eyeCornerIndices + noseRigidIndices + orbitalRimIndices

    /// Полное строго жёсткое подмножество для PnP (24 точки: углы глаз, нос, край орбит,
    /// верхний лоб и виски). Губы, челюсть, нижние щёки и брови полностью исключены.
    public static let rigidPnPIndices: [Int] =
        coreRigidPnPIndices + craniumAnchorIndices

    /// Нормированные веса для `rigidPnPIndices` (сумма = 1.0).
    /// Максимальный вес — у углов глаз и жёстких точек носа; минимальный — у крайних
    /// височных точек, подверженных окклюзии при повороте головы.
    public static let rigidPnPWeights: [(index: Int, weight: Double)] = {
        let raw: [(Int, Double)] = [
            // Углы глаз
            (33, 0.085), (133, 0.080), (362, 0.080), (263, 0.085),
            // Нос: кончик, переносица, глабелла, крылья и боковины
            (4, 0.085), (6, 0.065), (168, 0.060),
            (129, 0.075), (358, 0.075), (198, 0.045), (420, 0.045),
            // Инфраорбитальный край
            (117, 0.025), (119, 0.030), (121, 0.030),
            (346, 0.025), (348, 0.030), (350, 0.030),
            // Черепные опоры (верх лба, латеральная орбита, висок)
            (10, 0.015), (67, 0.012), (297, 0.012),
            (143, 0.012), (372, 0.012), (127, 0.006), (356, 0.006),
        ]
        let total = raw.reduce(0.0) { $0 + $1.1 }
        return raw.map { ($0.0, $0.1 / total) }
    }()

    // MARK: - Индексы радужки MediaPipe (468…477)

    /// Центр радужки правого глаза субъекта (image-left, рядом с `33`/`133`, `x < 0` в HCS).
    public static let rightIrisCenter: Int = 468
    /// 4 точки лимба правого глаза субъекта: `[medial(+x), top(-y), lateral(-x), bottom(+y)]`.
    public static let rightIrisLimb: [Int] = [469, 470, 471, 472]

    /// Центр радужки левого глаза субъекта (image-right, рядом с `362`/`263`, `x > 0` в HCS).
    public static let leftIrisCenter: Int = 473
    /// 4 точки лимба левого глаза субъекта: `[lateral(+x), top(-y), medial(-x), bottom(+y)]`.
    public static let leftIrisLimb: [Int] = [474, 475, 476, 477]

    // MARK: - Контуры век для EAR (Eye Aspect Ratio)

    /// 6 точек контура правого глаза субъекта `[p0, p1, p2, p3, p4, p5]` для формулы EAR:
    /// `p0 = 33` (внешний угол), `p3 = 133` (внутренний угол),
    /// пары `(160, 144)` и `(158, 153)` — вертикальные хорды верхнего и нижнего века.
    public static let rightEyeEARIndices: [Int] = [33, 160, 158, 133, 153, 144]

    /// 6 точек контура левого глаза субъекта `[p0, p1, p2, p3, p4, p5]` для формулы EAR:
    /// `p0 = 362` (внутренний угол), `p3 = 263` (внешний угол),
    /// пары `(385, 380)` и `(387, 373)` — вертикальные хорды верхнего и нижнего века.
    public static let leftEyeEARIndices: [Int] = [362, 385, 387, 263, 373, 380]

    // MARK: - Анатомические 3D-центры вращения глазных яблок в HCS (мм)

    /// Середина отрезка между углами правого глаза субъекта (`33` и `133`) в HCS, мм.
    public static let rightEyeMidpointHCS: SIMD3<Double> =
        0.5 * (CanonicalFaceData.verticesHCS[33] + CanonicalFaceData.verticesHCS[133])

    /// Середина отрезка между углами левого глаза субъекта (`362` и `263`) в HCS, мм.
    public static let leftEyeMidpointHCS: SIMD3<Double> =
        0.5 * (CanonicalFaceData.verticesHCS[362] + CanonicalFaceData.verticesHCS[263])

    /// 3D-центр вращения правого глазного яблока субъекта в HCS, мм:
    /// середина углов глаза, смещённая на `+12.5 мм` по `+Z` (вглубь головы).
    public static let rightEyeballCenterHCS: SIMD3<Double> =
        rightEyeMidpointHCS + SIMD3<Double>(0.0, 0.0, eyeballPosteriorOffsetMM.value)

    /// 3D-центр вращения левого глазного яблока субъекта в HCS, мм:
    /// середина углов глаза, смещённая на `+12.5 мм` по `+Z` (вглубь головы).
    public static let leftEyeballCenterHCS: SIMD3<Double> =
        leftEyeMidpointHCS + SIMD3<Double>(0.0, 0.0, eyeballPosteriorOffsetMM.value)

    /// Средняя точка между центрами обоих глазных яблок в HCS, мм (начало монокулярного луча).
    public static let midEyeballOriginHCS: SIMD3<Double> =
        0.5 * (rightEyeballCenterHCS + leftEyeballCenterHCS)

    /// Каноническое межзрачковое расстояние (IPD), мм (≈ 63.02 мм).
    public static let canonicalInterPupillaryDistanceMM = Millimeters(
        simd_length(leftEyeballCenterHCS - rightEyeballCenterHCS)
    )

    // MARK: - Вспомогательные функции

    /// Масштабирует весь 468-вершинный канонический меш на персональный коэффициент `scale`.
    public static func scaledMesh(scale: Double) -> [SIMD3<Double>] {
        CanonicalFaceData.verticesHCS.map { $0 * scale }
    }

    /// Масштабированная вершина по индексу (0..<468).
    public static func scaledVertex(_ index: Int, scale: Double = 1.0) -> SIMD3<Double> {
        CanonicalFaceData.verticesHCS[index] * scale
    }

    /// Масштабированные 3D-центры вращения глазных яблок в HCS.
    public static func eyeballCentersHCS(scale: Double = 1.0) -> (right: SIMD3<Double>, left: SIMD3<Double>) {
        (rightEyeballCenterHCS * scale, leftEyeballCenterHCS * scale)
    }

    /// Переводит центры глазных яблок из HCS в CCS по позе головы `pose` и масштабу лица `scale`.
    public static func eyeballCentersCCS(headPose: HeadPose,
                                         scale: Double = 1.0) -> (right: SIMD3<Double>, left: SIMD3<Double>) {
        let r = simd_matrix3x3(headPose.rotation)
        let t = headPose.translation
        return (r * (rightEyeballCenterHCS * scale) + t,
                r * (leftEyeballCenterHCS * scale) + t)
    }

    /// Вычисляет Eye Aspect Ratio (Soukupová & Čech 2016) для обоих глаз по 2D-лендмаркам.
    ///
    /// `EAR = (‖p1 − p5‖ + ‖p2 − p4‖) / (2 · ‖p0 − p3‖)`.
    /// Типичные значения: открытый глаз `≈ 0.22…0.35`, закрытый (моргание) `< 0.15`.
    public static func eyeAspectRatio(landmarks2D: [SIMD2<Double>]) -> (right: Double, left: Double) {
        (eyeAspectRatio(for: rightEyeEARIndices, in: landmarks2D),
         eyeAspectRatio(for: leftEyeEARIndices, in: landmarks2D))
    }

    /// EAR для произвольного 6-точечного контура `[p0, p1, p2, p3, p4, p5]`.
    public static func eyeAspectRatio(for indices: [Int], in landmarks2D: [SIMD2<Double>]) -> Double {
        guard indices.count == 6 else { return 0.0 }
        for idx in indices where idx < 0 || idx >= landmarks2D.count {
            return 0.0
        }
        let p0 = landmarks2D[indices[0]]
        let p1 = landmarks2D[indices[1]]
        let p2 = landmarks2D[indices[2]]
        let p3 = landmarks2D[indices[3]]
        let p4 = landmarks2D[indices[4]]
        let p5 = landmarks2D[indices[5]]

        let horizontal = simd_length(p0 - p3)
        guard horizontal > 1e-6 else { return 0.0 }
        let vertical1 = simd_length(p1 - p5)
        let vertical2 = simd_length(p2 - p4)
        return (vertical1 + vertical2) / (2.0 * horizontal)
    }
}
