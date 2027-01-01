use std::path::PathBuf;

use racetral::model::ModelLibrary;

#[test]
fn existing_glb_assets_import_without_rendering() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/models");
    let expected = [
        ("classic_coupe", [2.13, 1.5224, 3.91]),
        ("light_aircraft", [8.17, 1.9801, 6.59]),
        ("tube_buggy", [2.3009, 1.6798, 3.5969]),
    ];
    let mut library = ModelLibrary::new(root.clone());
    let expected_count = expected.len();
    let mut loaded_count = 0;

    for (id, expected_dimensions) in expected {
        assert!(
            root.join(format!("{id}.glb")).is_file(),
            "required model fixture {id} is missing"
        );
        loaded_count += 1;
        assert!(
            library
                .available_ids()
                .iter()
                .any(|available| available == id),
            "{id} is missing from available IDs"
        );
        let _ = library
            .load(id)
            .unwrap_or_else(|error| panic!("failed to import {id}: {error}"));
        let asset = library.get(id).expect("loaded asset was not cached");
        assert!(!asset.parts.is_empty(), "{id} has no parts");

        let dimensions = asset
            .dimensions()
            .unwrap_or_else(|| panic!("{id} has no bounds"));
        for axis in 0..3 {
            let expected = expected_dimensions[axis];
            let tolerance = 0.01 + expected * 0.02;
            assert!(
                (dimensions[axis] - expected).abs() <= tolerance,
                "{id} axis {axis}: expected approximately {expected}, got {}",
                dimensions[axis]
            );
        }

        let mut image_references = 0;
        for part in &asset.parts {
            assert_eq!(
                part.normals.len(),
                part.mesh.vertices.len(),
                "{id}/{} has misaligned normals",
                part.node_name
            );
            assert_eq!(
                part.uvs.len(),
                part.mesh.vertices.len(),
                "{id}/{} has misaligned UVs",
                part.node_name
            );
            assert!(part.normals.iter().all(|normal| normal.is_finite()));
            assert!(
                part.uvs
                    .iter()
                    .all(|uv| uv[0].is_finite() && uv[1].is_finite())
            );
            part.mesh.validate().unwrap_or_else(|error| {
                panic!("{id}/{} has invalid mesh data: {error}", part.node_name)
            });

            if let Some(image) = &part.material.base_color_image {
                image_references += 1;
                assert!(image.width > 0 && image.height > 0);
                let expected_length = image.width as usize * image.height as usize * 4;
                assert_eq!(
                    image.rgba.len(),
                    expected_length,
                    "{id} has invalid RGBA data"
                );
            }
        }
        assert!(
            image_references > 0,
            "{id} did not decode any embedded base-color images"
        );

        let soft_parts: Vec<_> = asset.soft_parts().collect();
        assert!(!soft_parts.is_empty(), "{id} has no soft parts selected");
        assert!(soft_parts.iter().all(|part| part.is_soft_part()));
        assert!(
            asset.parts.iter().all(|part| !part.node_name.is_empty()),
            "{id} lost node names"
        );
    }

    assert_eq!(
        loaded_count, expected_count,
        "not every model fixture was loaded"
    );
}
