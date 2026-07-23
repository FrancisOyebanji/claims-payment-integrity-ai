/*
 * ClaimsFeatureJob — Spark/Scala feature job for the Payment Integrity pipeline.
 *
 * Production shape of the feature step that src/detect.py prototypes in pandas:
 * on Databricks this runs distributed over the full claims table, writing a
 * feature table the Python training job (or Databricks AutoML) consumes.
 *
 * Reflects the JD stack: Scala + Spark on Databricks. Not executed in this repo's
 * CI (no Spark cluster); included as the scale-out target for the Python logic.
 *
 * Build: sbt package   Run: spark-submit --class pi.ClaimsFeatureJob claims-pi.jar
 */
package pi

import org.apache.spark.sql.{DataFrame, SparkSession}
import org.apache.spark.sql.expressions.Window
import org.apache.spark.sql.functions._

object ClaimsFeatureJob {

  def buildFeatures(claims: DataFrame): DataFrame = {
    // Duplicate-window signal: days since the prior identical claim
    val dupWindow = Window
      .partitionBy($"member_id", $"provider_id", $"codes")
      .orderBy($"service_date")

    val withDup = claims
      .withColumn("prev_service_date", lag($"service_date", 1).over(dupWindow))
      .withColumn("days_since_prior",
        datediff($"service_date", $"prev_service_date"))
      .withColumn("dup_window",
        when($"days_since_prior".isNotNull && $"days_since_prior" <= 7, 1).otherwise(0))

    // Provider-level upcoding rate (top-level E/M share)
    val provWindow = Window.partitionBy($"provider_id")
    val withProvider = withDup
      .withColumn("has_top_em", when($"codes".contains("P1004"), 1).otherwise(0))
      .withColumn("provider_upcode_rate",
        avg($"has_top_em").over(provWindow))

    // Coding-rule flags materialized as features
    withProvider
      .withColumn("unbundled",
        when($"codes".contains("P6001") && $"codes".contains("P6002")
          && !$"codes".contains("P6000"), 1).otherwise(0))
      .withColumn("label",
        when($"integrity_label" =!= "clean", 1).otherwise(0))
      .select("claim_id", "n_codes", "paid_amount", "has_top_em",
        "unbundled", "dup_window", "provider_upcode_rate", "label")
  }

  def main(args: Array[String]): Unit = {
    val spark = SparkSession.builder.appName("ClaimsFeatureJob").getOrCreate()
    import spark.implicits._

    val input  = args.headOption.getOrElse("/mnt/claims/claims_delta")
    val output = if (args.length > 1) args(1) else "/mnt/claims/pi_features_delta"

    val claims   = spark.read.format("delta").load(input)
    val features = buildFeatures(claims)

    features.write.format("delta").mode("overwrite").save(output)
    spark.stop()
  }
}
