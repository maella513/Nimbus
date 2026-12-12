// Séance 10 — Le cœur de Nimbus porté en Scala 3.
// Comparez chaque bloc avec son équivalent Python (séances 3 à 8) :
// ce que Python obtient par discipline, Scala l'impose par le compilateur.

package nimbus

import scala.annotation.tailrec

// ---------------------------------------------------------------------------
// S3 — Types algébriques : un `enum` Scala = le type somme `Measurement` Python.
// Le compilateur VÉRIFIE l'exhaustivité des `match` (essayez d'oublier un cas).
// ---------------------------------------------------------------------------

enum Measurement:
  case Valid(value: Double)
  case Missing
  case Outlier(raw: String, reason: String)

object Measurement:
  val missingValues: Set[String] = Set("", "NA", "-", "null")

  /** Exercice 10.1 — même spécification que `parse_measurement` (séance 3). Indice : `toDoubleOption`. */
  def parse(raw: String, min: Double, max: Double): Measurement =
    val text = raw.trim
    if missingValues.contains(text) then Measurement.Missing
    else text.toDoubleOption match
      case Some(v) if v >= min && v <= max => Measurement.Valid(v)
      case Some(_) => Measurement.Outlier(raw, "hors bornes")
      case None => Measurement.Outlier(raw, "non numérique")

  /** Exercice 10.2 */
  def valueOr(m: Measurement, default: Double): Double =
    m match
      case Measurement.Valid(v) => v
      case _ => default

// ---------------------------------------------------------------------------
// S4 — Récursion terminale : @tailrec fait vérifier par le compilateur que la
// récursion sera transformée en boucle (pas de trampoline nécessaire ici).
// ---------------------------------------------------------------------------

object Recursion:
  /** Exercice 10.3 — fold gauche récursif terminal sur une List Scala (immuable par défaut). */
  @tailrec
  def foldLeft[A, B](l: List[A], acc: B)(f: (B, A) => B): B =
    l match
      case Nil => acc
      case head :: tail => foldLeft(tail, f(acc, head))(f)

// ---------------------------------------------------------------------------
// S5 — Either + for-compréhension (= flat_map en chaîne, la notation « do » de Haskell)
// ---------------------------------------------------------------------------

final case class Reading(date: String, station: String, temperature: Measurement, humidity: Measurement)

object Validation:
  val stations: Set[String] = Set("VELIZY", "BREST", "LYON")

  def columns(line: String): Either[String, Array[String]] =
    val c = line.split(",", -1)
    if c.length == 4 then Right(c) else Left(s"attendu 4 colonnes, reçu ${c.length}")

  def date(s: String): Either[String, String] =
    scala.util.Try(java.time.LocalDate.parse(s)).toEither.left.map(_ => s"date invalide '$s'").map(_ => s)

  def station(s: String): Either[String, String] =
    if stations.contains(s) then Right(s) else Left(s"station inconnue '$s'")

  /** Exercice 10.4 — enchaîner colonnes, date, station avec une for-compréhension (fail-fast).
    * Ligne simplifiée : date,station,temperature,humidite
    */
  def parseLine(line: String): Either[String, Reading] =
    for
      c <- columns(line)
      d <- date(c(0))
      st <- station(c(1))
    yield Reading(d, st, Measurement.parse(c(2), -40, 50), Measurement.parse(c(3), 0, 100))

// ---------------------------------------------------------------------------
// S6 — Monoïdes comme CLASSES DE TYPES (type classes) : `given` / `using`.
// Python n'a pas d'équivalent direct : on passait le monoïde en argument explicite.
// ---------------------------------------------------------------------------

trait Monoid[A]:
  def empty: A
  extension (a: A) def |+|(b: A): A

final case class Stats(n: Int, total: Double, minimum: Double, maximum: Double):
  def mean: Option[Double] = Option.when(n > 0)(total / n)

object Stats:
  def of(x: Double): Stats = Stats(1, x, x, x)

  /** Exercice 10.5 — l'instance de monoïde pour Stats. */
  given Monoid[Stats] with
    def empty: Stats = Stats(0, 0.0, Double.PositiveInfinity, Double.NegativeInfinity)
    extension (a: Stats) def |+|(b: Stats): Stats =
      Stats(a.n + b.n, a.total + b.total, a.minimum.min(b.minimum), a.maximum.max(b.maximum))

given Monoid[Double] with
  def empty: Double = 0.0
  extension (a: Double) def |+|(b: Double): Double = a + b

/** Exercice 10.6 — foldMap générique : le monoïde est trouvé par le compilateur (`using`). */
def foldMap[A, B](xs: Iterable[A])(f: A => B)(using m: Monoid[B]): B =
  xs.foldLeft(m.empty)((acc, x) => acc |+| f(x))

// ---------------------------------------------------------------------------
// S8 — L'arbre de décision, type somme récursif, et son catamorphisme
// ---------------------------------------------------------------------------

enum Tree:
  case Leaf(rainProbability: Double, n: Int)
  case Node(variable: Int, threshold: Double, left: Tree, right: Tree)

object Tree:
  /** Exercice 10.7 */
  def fold[R](a: Tree)(fLeaf: (Double, Int) => R)(fNode: (Int, Double, R, R) => R): R =
    a match
      case Tree.Leaf(p, n) => fLeaf(p, n)
      case Tree.Node(v, t, left, right) => fNode(v, t, fold(left)(fLeaf)(fNode), fold(right)(fLeaf)(fNode))

  def depth(a: Tree): Int = fold(a)((_, _) => 0)((_, _, g, d) => 1 + g.max(d))

  def predict(a: Tree, x: IndexedSeq[Double]): Double = a match
    case Leaf(p, _)     => p
    case Node(v, s, g, d) => predict(if x(v) <= s then g else d, x)

@main def demo(): Unit =
  val lines = List("2025-01-01,VELIZY,4.5,88", "2025-01-02,BREST,999,80", "2025/01/03,LYON,3,70")
  lines.map(Validation.parseLine).foreach(println)
  val temperatures = lines.flatMap(l => Validation.parseLine(l).toOption)
    .map(_.temperature)
    .collect { case Measurement.Valid(v) => v }
  println(foldMap(temperatures)(Stats.of))
